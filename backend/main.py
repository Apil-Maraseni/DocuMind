
import os
import shutil
import tempfile
import pickle
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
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
    version="1.0.0"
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
STORAGE_FILE = STORAGE_DIR / "document.pkl"

document_store = {
    "chunks": None,
    "embeddings": None,
    "filename": None,
    "pages": None
}


def save_document():
    """Persist the currently active document."""

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    data = {
        "chunks": document_store["chunks"],
        "embeddings": document_store["embeddings"],
        "filename": document_store["filename"],
        "pages": document_store["pages"]
    }

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=STORAGE_DIR,
            delete=False,
            suffix=".tmp"
        ) as temp_file:

            temp_path = temp_file.name
            pickle.dump(data, temp_file)

        os.replace(temp_path, STORAGE_FILE)

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def load_saved_document():
    """Restore the previously uploaded document."""

    if not STORAGE_FILE.exists():
        print("No previously processed document found.")
        return

    try:
        with open(STORAGE_FILE, "rb") as file:
            data = pickle.load(file)

        document_store["chunks"] = data["chunks"]
        document_store["embeddings"] = data["embeddings"]
        document_store["filename"] = data["filename"]
        document_store["pages"] = data["pages"]

        print("Previously processed document restored.")
        print(f"Filename: {document_store['filename']}")
        print(f"Pages: {document_store['pages']}")
        print(f"Chunks: {len(document_store['chunks'])}")

    except Exception as e:
        print(f"Could not restore saved document: {e}")
        print("Please upload the PDF again.")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "document_loaded": document_store["chunks"] is not None,
        "filename": document_store["filename"]
    }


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

    print("Checking for previously saved document...")
    load_saved_document()


# --------------------------------------------------
# PDF UPLOAD
# --------------------------------------------------

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name

        print("Extracting PDF text...")
        pages = extract_text_from_pdf(temp_path)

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

        # Keep the existing document until the new one
        # has been completely processed and saved.

        previous_document = document_store.copy()

        document_store["chunks"] = chunks
        document_store["embeddings"] = embeddings
        document_store["filename"] = file.filename
        document_store["pages"] = len(pages)

        try:
            save_document()

        except Exception:
            document_store.update(previous_document)
            raise

        print("Document saved successfully.")

        return {
            "message": "PDF uploaded and processed successfully.",
            "filename": file.filename,
            "pages": len(pages),
            "chunks": len(chunks)
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()


# --------------------------------------------------
# QUESTION REQUEST
# --------------------------------------------------

class QuestionRequest(BaseModel):
    question: str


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

    chunks = document_store["chunks"]
    embeddings = document_store["embeddings"]

    if chunks is None or embeddings is None:
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF first."
        )

    model = app.state.embedding_model
    reranker = app.state.reranker

    try:
        print("Expanding query...")
        expanded_queries = expand_query(question)

        print("Retrieving relevant chunks...")
        candidates = {}

        for expanded_query in expanded_queries:

            results = hybrid_retrieve(
                query=expanded_query,
                chunks=chunks,
                embeddings=embeddings,
                model=model,
                top_k=75
            )

            for result in results:
                candidates[result["chunk_index"]] = result

        candidates = list(candidates.values())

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
                "chunk_index": chunk["chunk_index"],
                "pages": chunk["pages"],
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
