import os
import shutil
import tempfile
import pickle
import uuid
import time
import logging

from pathlib import Path
from datetime import datetime, timezone
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import chunk_pages

from src.embeddings import (
    load_embedding_model,
    generate_embeddings
)

from src.hybrid_retriever import hybrid_retrieve

from src.answer_generator import generate_answer

from src.temporal_reranker import apply_temporal_reranking
from src.table_reconstruction import (
    build_reconstruction_index,
    append_reconstructed_evidence,
    MAX_EXTRA_CHARS,
)
from src.table_enricher import (
    build_table_index,
    enrich_table_candidates,
    expand_table_evidence,
)
from src.context_enricher import (
    build_context_index,
    enrich_candidates,
    get_context_statistics
)


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

APP_VERSION = "2.4.0"

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Optimized retrieval configuration
CANDIDATE_K = 50
FINAL_K = 5

# Hierarchical contextual enrichment
ENABLE_CONTEXT_ENRICHMENT = True
ENABLE_TABLE_ENRICHMENT = True
ENABLE_TABLE_RECONSTRUCTION = True
ENABLE_TEMPORAL_RERANKING = True

# Document chunking configuration
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("uvicorn.error")


# ============================================================
# DOCUMENT STORAGE
# ============================================================

STORAGE_DIR = BASE_DIR / "data" / "processed"

DOCUMENTS_DIR = STORAGE_DIR / "documents"

PDF_STORAGE_DIR = BASE_DIR / "data" / "documents"

# Previous single-document storage
LEGACY_FILE = STORAGE_DIR / "document.pkl"

# In-memory document storage
documents = {}

# Independent contextual metadata for each document
context_indexes = {}
# Each document owns a separate (tables, chunk_to_table) tuple.
table_indexes = {}
reconstruction_indexes = {}

DOCUMENTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PDF_STORAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# DOCUMENT REGISTRATION
# ============================================================

def register_document(document):
    """
    Register a document and precompute its contextual metadata.

    The original document chunks and stored embeddings remain
    unchanged.

    Context indexes are maintained independently in memory.
    """

    document_id = document["document_id"]

    # Build contextual metadata once per document.

    context_index = build_context_index(
        document["chunks"]
    )

    statistics = get_context_statistics(
        context_index
    )

    # Use original chunks so the numbered heading stays on the first line.
    table_index = build_table_index(document["chunks"])
    logger.info(
        "Table index ready for %s: %d tables, %d fragments",
        document["filename"], len(table_index[0]), len(table_index[1])
    )
    table_indexes[document_id] = table_index
    reconstruction_indexes.pop(document_id, None)
    if ENABLE_TABLE_RECONSTRUCTION:
        try:
            reconstruction = build_reconstruction_index(document)
            reconstruction_indexes[document_id] = reconstruction
            logger.info("Strategy H | %s | %d reconstructed tables",
                        document_id, len(reconstruction.tables))
        except Exception:
            logger.exception("Table reconstruction unavailable for %s. Keeping Strategy G.", document_id)

    context_indexes[document_id] = context_index

    documents[document_id] = document

    logger.info(
        "Context index ready for %s: "
        "%d/%d chunks enriched (%.2f%%)",
        document["filename"],
        statistics["enriched_chunks"],
        statistics["total_chunks"],
        statistics["enrichment_coverage_percent"]
    )


# ============================================================
# SAVE DOCUMENT
# ============================================================

def save_document(document):
    """
    Save a processed document using atomic file replacement.

    Contextual metadata is reconstructed during registration
    and does not need to be persisted.
    """

    DOCUMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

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

        os.replace(
            temp_path,
            storage_file
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# ============================================================
# RESTORE SAVED DOCUMENTS
# ============================================================

def load_saved_documents():
    """
    Restore previously processed documents and rebuild their
    contextual indexes.

    Only trusted application-generated pickle files should
    be stored in the processed documents directory.
    """

    DOCUMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    documents.clear()

    context_indexes.clear()
    table_indexes.clear()
    reconstruction_indexes.clear()

    loaded_count = 0

    for storage_file in DOCUMENTS_DIR.glob("*.pkl"):

        try:

            with open(storage_file, "rb") as file:

                document = pickle.load(file)

            # Restore the document and its contextual metadata.

            register_document(document)

            loaded_count += 1

            logger.info(
                "Restored document: %s (%d chunks)",
                document["filename"],
                len(document["chunks"])
            )

        except Exception:

            logger.exception(
                "Could not restore document: %s",
                storage_file.name
            )

    # --------------------------------------------------------
    # LEGACY SINGLE-DOCUMENT MIGRATION
    # --------------------------------------------------------

    if loaded_count == 0 and LEGACY_FILE.exists():

        logger.info(
            "Migrating previous single-document storage..."
        )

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

                "uploaded_at": datetime.now(
                    timezone.utc
                ).isoformat()
            }

            save_document(document)

            register_document(document)

            # Archive the legacy file after successful migration.

            migrated_path = LEGACY_FILE.with_suffix(
                ".pkl.migrated"
            )

            if not migrated_path.exists():

                LEGACY_FILE.rename(migrated_path)

            logger.info(
                "Previous document migrated successfully."
            )

        except Exception:

            logger.exception(
                "Legacy document migration failed."
            )

    logger.info(
        "Total documents restored: %d",
        len(documents)
    )

    logger.info(
        "Total context indexes loaded: %d",
        len(context_indexes)
    )


# ============================================================
# APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load machine learning models and restore saved documents
    during application startup.
    """

    logger.info("Starting DocuMind API...")

    logger.info(
        "Application version: %s",
        APP_VERSION
    )

    # --------------------------------------------------------
    # LOAD EMBEDDING MODEL
    # --------------------------------------------------------

    logger.info("Loading embedding model...")

    app.state.embedding_model = load_embedding_model()

    # --------------------------------------------------------
    # LOAD CROSS-ENCODER
    # --------------------------------------------------------

    logger.info("Loading cross-encoder reranker...")

    app.state.reranker = CrossEncoder(
        RERANKER_NAME
    )

    logger.info("Models loaded successfully.")

    # --------------------------------------------------------
    # MODEL WARM-UP
    # --------------------------------------------------------

    logger.info("Warming up models...")

    app.state.embedding_model.encode(
        ["This is a warm-up query."],
        convert_to_numpy=True
    )

    app.state.reranker.predict([
        [
            "This is a warm-up question.",
            "This is a warm-up document."
        ]
    ])

    logger.info("Model warm-up completed.")

    # --------------------------------------------------------
    # RESTORE DOCUMENTS
    # --------------------------------------------------------

    logger.info("Restoring saved documents...")

    load_saved_documents()

    # --------------------------------------------------------
    # DISPLAY RETRIEVAL CONFIGURATION
    # --------------------------------------------------------

    logger.info(
        "Retrieval strategy: Single-query hybrid + reranking"
    )

    logger.info(
        "Candidate depth per document: %d",
        CANDIDATE_K
    )

    logger.info(
        "Final retrieval depth: %d",
        FINAL_K
    )

    logger.info("Query expansion: Disabled")

    logger.info(
        "Contextual enrichment: %s",
        "Enabled" if ENABLE_CONTEXT_ENRICHMENT else "Disabled"
    )

    logger.info("DocuMind API is ready.")

    try:

        yield

    finally:

        logger.info("Shutting down DocuMind API...")

        documents.clear()

        context_indexes.clear()
        table_indexes.clear()
        reconstruction_indexes.clear()

        app.state.embedding_model = None

        app.state.reranker = None

        logger.info("Shutdown completed.")


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(

    title="DocuMind API",

    description=(
        "AI-powered PDF question-answering system using "
        "hybrid retrieval, hierarchical contextual enrichment "
        "and cross-encoder reranking."
    ),

    version=APP_VERSION,

    lifespan=lifespan
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"]
)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    return {

        "status": "healthy",

        "version": APP_VERSION,

        "document_count": len(documents),

        "documents_loaded": len(documents) > 0,

        "context_indexes_loaded": len(context_indexes),
        "table_indexes_loaded": len(table_indexes),
        "reconstruction_indexes_loaded": len(reconstruction_indexes),

        "retrieval": {

            "strategy": "single_query_hybrid_reranking",

            "candidate_k_per_document": CANDIDATE_K,

            "final_k": FINAL_K,

            "query_expansion": False,
            "table_header_enrichment": ENABLE_TABLE_ENRICHMENT,
            "table_evidence_expansion": ENABLE_TABLE_ENRICHMENT,
            "table_reconstruction": ENABLE_TABLE_RECONSTRUCTION,
            "temporal_reranking": ENABLE_TEMPORAL_RERANKING,
            "max_extra_chars": MAX_EXTRA_CHARS,

            "contextual_enrichment": (
                ENABLE_CONTEXT_ENRICHMENT
            ),

            "reranker": RERANKER_NAME
        }
    }


# ============================================================
# GET ALL DOCUMENTS
# ============================================================

@app.get("/documents")
def get_documents():

    document_list = []

    for document in list(documents.values()):

        document_id = document["document_id"]

        pdf_path = PDF_STORAGE_DIR / f"{document_id}.pdf"

        document_list.append({

            "document_id": document_id,

            "filename": document["filename"],

            "pages": document["pages"],

            "chunks": len(document["chunks"]),

            "uploaded_at": document["uploaded_at"],

            "preview_available": pdf_path.exists()
        })

    document_list.sort(
        key=lambda item: item["uploaded_at"],
        reverse=True
    )

    return {

        "total_documents": len(document_list),

        "documents": document_list
    }


# ============================================================
# LEGACY DOCUMENT INFORMATION ENDPOINT
# ============================================================

@app.get("/document")
def get_document_info():
    """
    Preserve compatibility with the previous single-document API.
    """

    available_documents = list(documents.values())

    if not available_documents:

        return {

            "document_loaded": False,

            "message": "No document uploaded."
        }

    document = max(
        available_documents,
        key=lambda item: item["uploaded_at"]
    )

    return {

        "document_loaded": True,

        "document_id": document["document_id"],

        "filename": document["filename"],

        "pages": document["pages"],

        "chunks": len(document["chunks"])
    }


# ============================================================
# PDF PREVIEW
# ============================================================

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
                "Please upload this document again "
                "to enable preview."
            )
        )

    return FileResponse(

        path=str(pdf_path),

        media_type="application/pdf",

        filename=Path(document["filename"]).name,

        content_disposition_type="inline"
    )


# ============================================================
# DOCUMENT DELETION
# ============================================================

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

        # Remove original PDF.

        if pdf_path.exists():
            pdf_path.unlink()

        # Remove processed document.

        if storage_file.exists():
            storage_file.unlink()

        # Remove in-memory document and contextual metadata.

        documents.pop(document_id, None)

        context_indexes.pop(document_id, None)
        table_indexes.pop(document_id, None)
        reconstruction_indexes.pop(document_id, None)

        logger.info(
            "Deleted document and context index: %s",
            document_id
        )

        return {

            "message": "Document deleted successfully.",

            "document_id": document_id,

            "filename": document["filename"]
        }

    except Exception as error:

        logger.exception(
            "Document deletion failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to delete document."
        ) from error


# ============================================================
# PDF UPLOAD AND PROCESSING
# ============================================================

@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    """
    Save the uploaded PDF, extract text, generate chunks,
    compute embeddings and construct contextual metadata.
    """

    if not (file.filename or "").lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    document_id = str(uuid.uuid4())

    pdf_path = PDF_STORAGE_DIR / f"{document_id}.pdf"

    storage_file = DOCUMENTS_DIR / f"{document_id}.pkl"

    try:

        # ----------------------------------------------------
        # 1. SAVE ORIGINAL PDF
        # ----------------------------------------------------

        with open(pdf_path, "wb") as destination:

            shutil.copyfileobj(
                file.file,
                destination
            )

        logger.info(
            "Processing uploaded PDF: %s",
            file.filename
        )

        # ----------------------------------------------------
        # 2. EXTRACT PDF TEXT
        # ----------------------------------------------------

        logger.info("Extracting PDF text...")

        pages = extract_text_from_pdf(
            str(pdf_path)
        )

        if not pages:

            raise HTTPException(
                status_code=400,
                detail="No readable text found in the PDF."
            )

        # ----------------------------------------------------
        # 3. GENERATE DOCUMENT CHUNKS
        # ----------------------------------------------------

        logger.info("Generating document chunks...")

        model = app.state.embedding_model

        chunks = chunk_pages(

            pages,

            tokenizer=model.tokenizer,

            chunk_size=CHUNK_SIZE,

            overlap=CHUNK_OVERLAP
        )

        if not chunks:

            raise HTTPException(
                status_code=400,
                detail="Could not generate document chunks."
            )

        logger.info(
            "Generated %d document chunks.",
            len(chunks)
        )

        # ----------------------------------------------------
        # 4. GENERATE ORIGINAL EMBEDDINGS
        # ----------------------------------------------------

        logger.info("Generating embeddings...")

        embeddings = generate_embeddings(
            chunks,
            model
        )

        # ----------------------------------------------------
        # 5. PREPARE DOCUMENT
        # ----------------------------------------------------

        document = {

            "document_id": document_id,

            "filename": file.filename,

            "pages": len(pages),

            "chunks": chunks,

            "embeddings": embeddings,

            "uploaded_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        # ----------------------------------------------------
        # 6. SAVE ORIGINAL PROCESSED DOCUMENT
        # ----------------------------------------------------

        save_document(document)

        # ----------------------------------------------------
        # 7. BUILD CONTEXT INDEX AND REGISTER DOCUMENT
        # ----------------------------------------------------

        logger.info(
            "Building hierarchical context index..."
        )

        register_document(document)

        logger.info(
            "Document saved successfully: %s",
            document_id
        )

        return {

            "message": (
                "PDF uploaded and processed successfully."
            ),

            "document_id": document_id,

            "filename": file.filename,

            "pages": len(pages),

            "chunks": len(chunks)
        }

    except HTTPException:

        pdf_path.unlink(missing_ok=True)

        storage_file.unlink(missing_ok=True)

        documents.pop(document_id, None)

        context_indexes.pop(document_id, None)
        table_indexes.pop(document_id, None)
        reconstruction_indexes.pop(document_id, None)

        raise

    except Exception as error:

        pdf_path.unlink(missing_ok=True)

        storage_file.unlink(missing_ok=True)

        documents.pop(document_id, None)

        context_indexes.pop(document_id, None)
        table_indexes.pop(document_id, None)
        reconstruction_indexes.pop(document_id, None)

        logger.exception("PDF processing failed.")

        raise HTTPException(
            status_code=500,
            detail="Failed to process the uploaded PDF."
        ) from error

    finally:

        file.file.close()


# ============================================================
# QUESTION REQUEST SCHEMA
# ============================================================

class QuestionRequest(BaseModel):

    question: str

    document_ids: list[str] | None = None


# ============================================================
# DOCUMENT SELECTION
# ============================================================

def get_selected_documents(document_ids):
    """
    Return selected documents.

    If document IDs are omitted, search all uploaded documents.
    Duplicate document IDs are ignored.
    """

    if not documents:

        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF first."
        )

    if document_ids is None:

        selected_documents = list(
            documents.values()
        )

    else:

        selected_documents = []

        unique_ids = dict.fromkeys(document_ids)

        for document_id in unique_ids:

            document = documents.get(document_id)

            if document is None:

                raise HTTPException(
                    status_code=404,
                    detail=f"Document not found: {document_id}"
                )

            selected_documents.append(document)

    if not selected_documents:

        raise HTTPException(
            status_code=400,
            detail="No documents selected."
        )

    return selected_documents


# ============================================================
# OPTIMIZED SINGLE-QUERY HYBRID RETRIEVAL
# ============================================================

def retrieve_candidates(
    question,
    selected_documents,
    model
):
    """
    Retrieve up to CANDIDATE_K candidates per selected document.

    Hybrid retrieval operates on original chunk text and
    original embeddings.

    Contextual enrichment is applied after retrieval.
    """

    candidates = []

    for document in selected_documents:

        chunks = document["chunks"]

        if not chunks:
            continue

        # Handle documents containing fewer than CANDIDATE_K chunks.

        candidate_depth = min(
            CANDIDATE_K,
            len(chunks)
        )

        results = hybrid_retrieve(

            query=question,

            chunks=chunks,

            embeddings=document["embeddings"],

            model=model,

            top_k=candidate_depth
        )

        for result in results:

            chunk_index = int(
                result["chunk_index"]
            )

            original_chunk = chunks[chunk_index]

            candidates.append({

                "document_id": document["document_id"],

                "filename": document["filename"],

                "chunk_index": chunk_index,

                "text": result["text"],

                "pages": result["pages"],

                "locations": original_chunk.get(
                    "locations",
                    []
                ),

                "rrf_score": float(
                    result["rrf_score"]
                ),

                "cosine_similarity": float(
                    result["cosine_similarity"]
                )
            })

    return candidates


# ============================================================
# CROSS-ENCODER RERANKING
# ============================================================

def rerank_candidates(
    question,
    candidates,
    reranker
):
    """
    Rerank candidate chunks using MiniLM-L6.

    When contextual enrichment is enabled, candidate text
    includes the available parent-section headings.

    Ranking is performed globally across selected documents.
    """

    if not candidates:
        return []

    pairs = [

        [question, candidate["text"]]

        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    if len(scores) != len(candidates):

        raise ValueError(
            "Reranker returned an unexpected number of scores."
        )

    ranked_candidates = []

    for candidate, score in zip(
        candidates,
        scores
    ):

        updated_candidate = candidate.copy()

        updated_candidate["rerank_score"] = float(score)

        ranked_candidates.append(
            updated_candidate
        )

    ranked_candidates.sort(

        key=lambda item: item["rerank_score"],

        reverse=True
    )

    # Keep the entire ranking until after expansion. Lower-ranked siblings
    # must retain their own model scores when they enter the final five.
    return ranked_candidates


# ============================================================
# SOURCE CITATION GENERATION
# ============================================================

def build_sources(retrieved_chunks):
    """
    Construct source references for the frontend.

    Preserve original document identifiers, page numbers
    and highlighting coordinates.
    """

    return [

        {

            "document_id": chunk["document_id"],

            "filename": chunk["filename"],

            "chunk_index": chunk["chunk_index"],

            "pages": chunk["pages"],

            "locations": chunk["locations"],

            # Null for a fragment added from outside the original candidate pool.
            "rerank_score": chunk["rerank_score"],
            "table_number": chunk.get("table_number"),
            "table_anchor_index": chunk.get("table_anchor_index"),
            "outside_candidate_pool": chunk.get("outside_candidate_pool", False),
            "table_reconstructed": bool(chunk.get("table_reconstructed")),
            "chunk_indices": chunk.get("chunk_indices", [chunk["chunk_index"]]),
            "pages_by_chunk": chunk.get("pages_by_chunk", {}),
            "temporal_promoted": bool(chunk.get("temporal_promoted")),
            "temporal_original_rank": chunk.get("temporal_original_rank"),
            "temporal_replaced_chunk_index": chunk.get("temporal_replaced_chunk_index"),
            "row_origins": chunk.get("row_origins", []),
            "table_header_index": chunk.get("table_header_index"),
            "table_caption_index": chunk.get("table_caption_index"),
        }

        for chunk in retrieved_chunks
    ]


# ============================================================
# QUESTION ANSWERING
# ============================================================

@app.post("/ask")
def ask_question(request: QuestionRequest):

    request_start = time.perf_counter()

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    selected_documents = get_selected_documents(
        request.document_ids
    )

    model = app.state.embedding_model

    reranker = app.state.reranker

    try:

        logger.info(
            "========== QUESTION PROCESSING =========="
        )

        logger.info(
            "Selected documents: %d",
            len(selected_documents)
        )

        # ----------------------------------------------------
        # 1. SINGLE-QUERY HYBRID RETRIEVAL
        # ----------------------------------------------------

        logger.info(
            "Retrieving candidates using single-query hybrid..."
        )

        retrieval_start = time.perf_counter()

        candidates = retrieve_candidates(

            question,

            selected_documents,

            model
        )

        retrieval_time = (
            time.perf_counter() - retrieval_start
        )

        if not candidates:

            raise HTTPException(
                status_code=404,
                detail="No relevant document content found."
            )

        logger.info(
            "Retrieved candidates: %d",
            len(candidates)
        )

        logger.info(
            "Hybrid retrieval time: %.4fs",
            retrieval_time
        )

        # ----------------------------------------------------
        # 2. HIERARCHICAL CONTEXTUAL ENRICHMENT
        # ----------------------------------------------------

        enrichment_time = 0.0

        if ENABLE_CONTEXT_ENRICHMENT:

            logger.info(
                "Applying hierarchical contextual enrichment..."
            )

            enrichment_start = time.perf_counter()

            candidates = enrich_candidates(

                candidates,

                context_indexes
            )

            enrichment_time = (
                time.perf_counter() - enrichment_start
            )

            logger.info(
                "Contextual enrichment time: %.6fs",
                enrichment_time
            )

        # ----------------------------------------------------
        # 2b. STRATEGY G: TABLE HEADERS BEFORE RERANKING
        header_time = 0.0
        if ENABLE_TABLE_ENRICHMENT:
            header_start = time.perf_counter()
            candidates = enrich_table_candidates(candidates, table_indexes)
            header_time = time.perf_counter() - header_start
            logger.info(
                "Strategy G | Header-enriched candidates: %d/%d | %.3f ms",
                sum(bool(c.get("table_header_enriched")) for c in candidates),
                len(candidates), header_time * 1000
            )

        # 3. CROSS-ENCODER RERANKING
        # ----------------------------------------------------

        logger.info(
            "Reranking candidate chunks..."
        )

        reranking_start = time.perf_counter()

        ranked_candidates = rerank_candidates(

            question,

            candidates,

            reranker
        )

        reranking_time = (
            time.perf_counter() - reranking_start
        )

        # 3b. Expand document-local table evidence in source order. Every
        # fragment consumes one slot, including siblings outside the pool.
        expansion_time = 0.0
        if ENABLE_TABLE_ENRICHMENT:
            expansion_start = time.perf_counter()
            retrieved_chunks = expand_table_evidence(
                ranked_candidates=ranked_candidates,
                selected_documents=selected_documents,
                table_indexes=table_indexes,
                context_indexes=context_indexes if ENABLE_CONTEXT_ENRICHMENT else None,
                final_k=FINAL_K,
            )
            expansion_time = time.perf_counter() - expansion_start
            logger.info(
                "Strategy G | Table siblings: %d | Outside pool: %d | %.3f ms",
                sum(bool(c.get("table_expanded")) for c in retrieved_chunks),
                sum(bool(c.get("outside_candidate_pool")) for c in retrieved_chunks),
                expansion_time * 1000
            )
        else:
            retrieved_chunks = ranked_candidates[:FINAL_K]

        if not retrieved_chunks:

            raise HTTPException(
                status_code=404,
                detail="No relevant chunks remained after reranking."
            )

        # Preserve source numbering by appending only after final selection.
        # Strategy B operates on the final Strategy G selection before H.
        temporal_start = time.perf_counter()
        if ENABLE_TEMPORAL_RERANKING:
            try:
                retrieved_chunks = apply_temporal_reranking(
                    question, ranked_candidates, retrieved_chunks, selected_documents
                )
            except Exception:
                logger.exception("Temporal reranking failed. Retaining Strategy G.")
            if retrieved_chunks[-1].get("temporal_promoted"):
                promoted = retrieved_chunks[-1]
                logger.info(
                    "Strategy B | Chunk %d | Rank %d -> %d | Replaced chunk %d",
                    promoted["chunk_index"], promoted["temporal_original_rank"],
                    len(retrieved_chunks), promoted["temporal_replaced_chunk_index"],
                )
        temporal_time = time.perf_counter() - temporal_start

        reconstruction_time = 0.0
        if ENABLE_TABLE_RECONSTRUCTION:
            start_h = time.perf_counter()
            original_count = len(retrieved_chunks)
            try:
                retrieved_chunks = append_reconstructed_evidence(
                    retrieved_chunks, reconstruction_indexes,
                    max_extra_chars=MAX_EXTRA_CHARS,
                )
            except Exception:
                logger.exception("Strategy H failed. Keeping original sources.")
            reconstruction_time = time.perf_counter() - start_h
            if len(retrieved_chunks) > original_count:
                extra = retrieved_chunks[-1]
                logger.info("Strategy H | Source %d | Table %s | Chunks %s | %d chars",
                            len(retrieved_chunks), extra["table_number"],
                            extra["chunk_indices"], len(extra["text"]))

        pipeline_time = (

            retrieval_time

            + enrichment_time

            + header_time
            + reranking_time
            + expansion_time
            + temporal_time
            + reconstruction_time
        )

        logger.info(
            "Reranking time: %.4fs",
            reranking_time
        )

        logger.info(
            "Total retrieval pipeline time: %.4fs",
            pipeline_time
        )

        logger.info(
            "Final retrieved chunks: %s",
            [
                (
                    chunk["document_id"],
                    chunk["chunk_index"]
                )
                for chunk in retrieved_chunks
            ]
        )

        # ----------------------------------------------------
        # 4. FINAL CONTEXT DIAGNOSTICS
        # ----------------------------------------------------

        if ENABLE_CONTEXT_ENRICHMENT:

            enriched_final_count = sum(

                bool(chunk.get("context_enriched"))

                for chunk in retrieved_chunks
            )

            logger.info(
                "Enriched final chunks: %d/%d",
                enriched_final_count,
                len(retrieved_chunks)
            )

            for rank, chunk in enumerate(
                retrieved_chunks,
                start=1
            ):

                logger.info(
                    "Rank %d | Chunk %d | Parents: %s",
                    rank,
                    chunk["chunk_index"],
                    chunk.get("parent_headings", [])
                )

        # ----------------------------------------------------
        # 5. EVIDENCE-GROUNDED ANSWER GENERATION
        # ----------------------------------------------------

        logger.info(
            "Generating answer using retrieved context..."
        )

        generation_start = time.perf_counter()

        # The enriched candidate text is passed directly
        # to Gemini through the existing answer generator.

        answer = generate_answer(

            question,

            retrieved_chunks
        )

        generation_time = (
            time.perf_counter() - generation_start
        )

        if not isinstance(answer, str) or not answer.strip():

            raise HTTPException(
                status_code=502,
                detail=(
                    "The answer generation service returned "
                    "an empty response. Please try again."
                )
            )

        logger.info(
            "Answer generation time: %.4fs",
            generation_time
        )

        # ----------------------------------------------------
        # 6. BUILD SOURCE CITATIONS
        # ----------------------------------------------------

        sources = build_sources(
            retrieved_chunks
        )

        # ----------------------------------------------------
        # 7. TOTAL REQUEST LATENCY
        # ----------------------------------------------------

        total_time = (
            time.perf_counter() - request_start
        )

        logger.info(
            "Total question processing time: %.4fs",
            total_time
        )

        logger.info(
            "========================================="
        )

        # ----------------------------------------------------
        # 8. RETURN FRONTEND RESPONSE
        # ----------------------------------------------------

        return {

            "question": question,

            "answer": answer.strip(),

            "sources": sources
        }

    except HTTPException:

        raise

    except Exception as error:

        logger.exception(
            "Question processing failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to process the question."
        ) from error


