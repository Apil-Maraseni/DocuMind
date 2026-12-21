
import os
import shutil
import tempfile
import pickle
import uuid

from pathlib import Path
from datetime import datetime, timezone

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import chunk_pages
from src.embeddings import load_embedding_model, generate_embeddings
from src.hybrid_retriever import hybrid_retrieve
from src.query_expansion import expand_query
from src.answer_generator import generate_answer


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="DocuMind API",
    description="AI-powered PDF question-answering system",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# DOCUMENT STORAGE
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

STORAGE_DIR = BASE_DIR / "data" / "processed"
DOCUMENTS_DIR = STORAGE_DIR / "documents"

# Original uploaded PDFs are stored separately.
PDF_STORAGE_DIR = BASE_DIR / "data" / "documents"

# Legacy storage from the previous version.
LEGACY_FILE = STORAGE_DIR / "document.pkl"

documents = {}

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
PDF_STORAGE_DIR.mkdir(parents=True, exist_ok=True)


def save_document(document):
    """Save one document independently using atomic replacement."""

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    document_id = document["document_id"]
    storage_file = DOCUMENTS_DIR / f"{document_id}.pkl"

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=DOCUMENTS_DIR,
            delete=False,
            suffix=".tmp"
        ) as temp_file:

            temp_path = temp_file.name
            pickle.dump(document, temp_file)

        os.replace(temp_path, storage_file)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def load_saved_documents():
    """Restore all previously uploaded documents."""

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    loaded_count = 0

    for storage_file in DOCUMENTS_DIR.glob("*.pkl"):

        try:
            with open(storage_file, "rb") as file:
                document = pickle.load(file)

            document_id = document["document_id"]

            documents[document_id] = document
            loaded_count += 1

            print(
                f"Restored: {document['filename']} "
                f"({len(document['chunks'])} chunks)"
            )

        except Exception as e:
            print(f"Could not restore {storage_file.name}: {e}")

    # Migrate the previous single-document storage.
    if loaded_count == 0 and LEGACY_FILE.exists():

        print("Migrating previous single-document storage...")

        try:
            with open(LEGACY_FILE, "rb") as file:
                old_data = pickle.load(file)

            document_id = str(uuid.uuid4())

            document = {
                "document_id": document_id,
                "filename": old_data["filename"],
                "pages": old_data["pages"],
                "chunks": old_data["chunks"],
                "embeddings": old_data["embeddings"],
                "uploaded_at": datetime.now(timezone.utc).isoformat()
            }

            save_document(document)
            documents[document_id] = document

            print("Previous document migrated successfully.")

        except Exception as e:
            print(f"Document migration failed: {e}")

    print(f"Total documents restored: {len(documents)}")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "document_count": len(documents),
        "documents_loaded": len(documents) > 0
    }


# --------------------------------------------------
# DOCUMENT INFORMATION
# --------------------------------------------------

@app.get("/documents")
def get_documents():

    document_list = []

    for document in documents.values():

        pdf_path = PDF_STORAGE_DIR / f"{document['document_id']}.pdf"

        document_list.append({
            "document_id": document["document_id"],
            "filename": document["filename"],
            "pages": document["pages"],
            "chunks": len(document["chunks"]),
            "uploaded_at": document["uploaded_at"],
            "preview_available": pdf_path.exists()
        })

    document_list.sort(
        key=lambda x: x["uploaded_at"],
        reverse=True
    )

    return {
        "total_documents": len(document_list),
        "documents": document_list
    }


# Keep the old endpoint working for compatibility.
@app.get("/document")
def get_document_info():

    if not documents:
        return {
            "document_loaded": False,
            "message": "No document uploaded."
        }

    document = max(
        documents.values(),
        key=lambda x: x["uploaded_at"]
    )

    return {
        "document_loaded": True,
        "document_id": document["document_id"],
        "filename": document["filename"],
        "pages": document["pages"],
        "chunks": len(document["chunks"])
    }


# --------------------------------------------------
# PDF PREVIEW
# --------------------------------------------------

@app.get("/documents/{document_id}/pdf")
def preview_document(document_id: str):

    document = documents.get(document_id)

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    pdf_path = PDF_STORAGE_DIR / f"{document_id}.pdf"

    if not pdf_path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "Original PDF is unavailable. "
                "Please upload this document again to enable preview."
            )
        )

    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=Path(document["filename"]).name,
        content_disposition_type="inline"
    )


# --------------------------------------------------
# DOCUMENT DELETION
# --------------------------------------------------

@app.delete("/documents/{document_id}")
def delete_document(document_id: str):

    document = documents.get(document_id)

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    storage_file = DOCUMENTS_DIR / f"{document_id}.pkl"
    pdf_path = PDF_STORAGE_DIR / f"{document_id}.pdf"

    try:
        if pdf_path.exists():
            pdf_path.unlink()

        if storage_file.exists():
            storage_file.unlink()

        documents.pop(document_id)

        return {
            "message": "Document deleted successfully.",
            "document_id": document_id,
            "filename": document["filename"]
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------------------------
# MODEL INITIALIZATION
# --------------------------------------------------

@app.on_event("startup")
def load_models():

    print("Loading embedding model...")
    app.state.embedding_model = load_embedding_model()

    print("Loading cross-encoder...")
    app.state.reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    print("Models loaded successfully.")

    print("Restoring saved documents...")
    load_saved_documents()


# --------------------------------------------------
# PDF UPLOAD
# --------------------------------------------------

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    document_id = str(uuid.uuid4())
    pdf_path = PDF_STORAGE_DIR / f"{document_id}.pdf"

    try:
        # Permanently save the original PDF.
        with open(pdf_path, "wb") as destination:
            shutil.copyfileobj(file.file, destination)

        print(f"Processing PDF: {file.filename}")

        print("Extracting PDF text...")
        pages = extract_text_from_pdf(str(pdf_path))

        if not pages:
            raise HTTPException(
                status_code=400,
                detail="No readable text found in the PDF."
            )

        print("Generating chunks...")
        model = app.state.embedding_model

        chunks = chunk_pages(
            pages,
            tokenizer=model.tokenizer,
            chunk_size=200,
            overlap=40
        )

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="Could not generate document chunks."
            )

        print("Generating embeddings...")
        embeddings = generate_embeddings(chunks, model)

        document = {
            "document_id": document_id,
            "filename": file.filename,
            "pages": len(pages),
            "chunks": chunks,
            "embeddings": embeddings,
            "uploaded_at": datetime.now(timezone.utc).isoformat()
        }

        # Save processed data before adding it to active memory.
        save_document(document)
        documents[document_id] = document

        print(f"Document saved: {document_id}")

        return {
            "message": "PDF uploaded and processed successfully.",
            "document_id": document_id,
            "filename": file.filename,
            "pages": len(pages),
            "chunks": len(chunks)
        }

    except HTTPException:
        if pdf_path.exists():
            pdf_path.unlink()
        raise

    except Exception as e:
        if pdf_path.exists():
            pdf_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        await file.close()


# --------------------------------------------------
# QUESTION REQUEST
# --------------------------------------------------

class QuestionRequest(BaseModel):
    question: str
    document_ids: list[str] | None = None


# --------------------------------------------------
# QUESTION ANSWERING
# --------------------------------------------------

@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    if not documents:
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF first."
        )

    # Search selected documents, or all documents if IDs are omitted.
    if request.document_ids is not None:

        selected_documents = []

        for document_id in request.document_ids:

            document = documents.get(document_id)

            if document is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Document not found: {document_id}"
                )

            selected_documents.append(document)

    else:
        selected_documents = list(documents.values())

    if not selected_documents:
        raise HTTPException(
            status_code=400,
            detail="No documents selected."
        )

    model = app.state.embedding_model
    reranker = app.state.reranker

    try:
        print("Expanding query...")
        expanded_queries = expand_query(question)

        print("Retrieving relevant chunks...")
        
        print("Retrieving relevant chunks...")
        candidates = {}

        for document in selected_documents:

            for expanded_query in expanded_queries:

                results = hybrid_retrieve(
                    query=expanded_query,
                    chunks=document["chunks"],
                    embeddings=document["embeddings"],
                    model=model,
                    top_k=75
                )

                for result in results:

                    chunk_index = result["chunk_index"]

                    candidate_id = (
                        document["document_id"],
                        chunk_index
                    )

                    if candidate_id not in candidates:

                        enriched_result = result.copy()

                        enriched_result["document_id"] = (
                            document["document_id"]
                        )

                        enriched_result["filename"] = (
                            document["filename"]
                        )

                        enriched_result["retrieval_evidence"] = []

                        candidates[candidate_id] = enriched_result

                    candidates[candidate_id]["retrieval_evidence"].append({
                        "query": expanded_query,
                        "rrf_score": result["rrf_score"],
                        "cosine_similarity": result["cosine_similarity"]
                    })

        candidates = list(candidates.values())

        # Aggregate retrieval evidence across query variants.
        for chunk in candidates:

            evidence = chunk["retrieval_evidence"]

            chunk["aggregated_rrf_score"] = sum(
                item["rrf_score"]
                for item in evidence
            )

            chunk["query_match_count"] = len(evidence)


        if not candidates:
            raise HTTPException(
                status_code=404,
                detail="No relevant document content found."
            )

        print("Reranking candidates...")

        pairs = [
            [question, chunk["text"]]
            for chunk in candidates
        ]

        scores = reranker.predict(pairs)

        for chunk, score in zip(candidates, scores):
            chunk["rerank_score"] = float(score)

        ranked_chunks = sorted(
            candidates,
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        retrieved_chunks = ranked_chunks[:5]

        print("Generating answer...")

        answer = generate_answer(
            question,
            retrieved_chunks
        )

        sources = [
            {
                "document_id": chunk["document_id"],
                "filename": chunk["filename"],
                "chunk_index": chunk["chunk_index"],
                "pages": chunk["pages"],
                "locations": selected_documents[
                    next(
                        i for i, doc in enumerate(selected_documents)
                        if doc["document_id"] == chunk["document_id"]
                    )
                ]["chunks"][chunk["chunk_index"]].get("locations", []),
                "rerank_score": chunk["rerank_score"]
            }
            for chunk in retrieved_chunks
        ]

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
