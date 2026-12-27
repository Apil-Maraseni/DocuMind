
import json
import pickle
import time
from pathlib import Path

from sentence_transformers import CrossEncoder

from src.embeddings import load_embedding_model
from src.hybrid_retriever import hybrid_retrieve
from src.query_expansion import expand_query


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENTS_DIR = BASE_DIR / "data" / "processed" / "documents"
OUTPUT_PATH = BASE_DIR / "evaluation" / "q15_reformulation_results.json"

CANDIDATE_K = 75
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RELEVANT_CHUNKS = {103}

QUESTIONS = {
    "Original": (
        "How does Random Forest generate its final prediction?"
    ),

    "Majority voting": (
        "What is majority voting in Random Forest, "
        "and how does it determine the final class?"
    ),

    "Tree combination": (
        "How are predictions from individual decision trees "
        "combined to produce the final Random Forest output?"
    ),

    "Final classification": (
        "How does Random Forest produce its final classification "
        "from the predictions of individual decision trees?"
    )
}


# ==========================================
# LOAD DOCUMENT
# ==========================================

def load_document():

    for file_path in DOCUMENTS_DIR.glob("*.pkl"):

        with open(file_path, "rb") as file:
            document = pickle.load(file)

        if document["filename"] == "Sample.pdf":
            print("Loaded:", document["filename"])
            return document

    raise FileNotFoundError("Sample.pdf not found")


# ==========================================
# BUILD FIXED CANDIDATE POOL
# ==========================================

def build_candidates(chunks, embeddings, model):

    original_question = QUESTIONS["Original"]

    print("\nGenerating expanded queries...")

    expanded_queries = expand_query(original_question)

    for query in expanded_queries:
        print("-", query)

    candidates = {}

    start = time.perf_counter()

    for query in expanded_queries:

        results = hybrid_retrieve(
            query=query,
            chunks=chunks,
            embeddings=embeddings,
            model=model,
            top_k=CANDIDATE_K
        )

        for result in results:

            index = result["chunk_index"]

            if index not in candidates:

                candidates[index] = {
                    "chunk_index": index,
                    "text": result["text"],
                    "rrf_score": 0.0
                }

            candidates[index]["rrf_score"] += (
                result["rrf_score"]
            )

    candidates = sorted(
        candidates.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    elapsed = time.perf_counter() - start

    print("\nCandidate pool size:", len(candidates))
    print("Candidate retrieval time:", round(elapsed, 3), "seconds")

    print(
        "Relevant chunk 103 present:",
        any(c["chunk_index"] == 103 for c in candidates)
    )

    return candidates


# ==========================================
# RERANK FIXED CANDIDATE POOL
# ==========================================

def rerank_candidates(question, candidates, reranker):

    pairs = [
        [question, candidate["text"]]
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    ranked = []

    for candidate, score in zip(candidates, scores):

        ranked.append({
            "chunk_index": candidate["chunk_index"],
            "rrf_score": candidate["rrf_score"],
            "rerank_score": float(score)
        })

    ranked.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return ranked


# ==========================================
# MAIN EXPERIMENT
# ==========================================

def main():

    document = load_document()

    chunks = document["chunks"]
    embeddings = document["embeddings"]

    print("\nLoading embedding model...")
    model = load_embedding_model()

    candidates = build_candidates(
        chunks,
        embeddings,
        model
    )

    print("\nLoading cross-encoder...")
    reranker = CrossEncoder(RERANKER_NAME)

    results = {}

    print("\n" + "=" * 75)
    print("Q15 QUERY REFORMULATION EXPERIMENT")
    print("=" * 75)

    for name, question in QUESTIONS.items():

        print("\n" + "-" * 75)
        print("CONFIGURATION:", name)
        print("Question:", question)
        print("-" * 75)

        start = time.perf_counter()

        ranked = rerank_candidates(
            question,
            candidates,
            reranker
        )

        elapsed = time.perf_counter() - start

        top5 = ranked[:5]
        top10 = ranked[:10]

        relevant_positions = []

        for rank, item in enumerate(ranked, start=1):

            if item["chunk_index"] in RELEVANT_CHUNKS:

                relevant_positions.append({
                    "chunk_index": item["chunk_index"],
                    "rank": rank,
                    "score": item["rerank_score"]
                })

        print("\nTop 5:")

        for rank, item in enumerate(top5, start=1):

            print(
                f"{rank}. Chunk {item['chunk_index']} "
                f"| Score: {item['rerank_score']:.6f}"
            )

        print("\nTop 10:")
        print([item["chunk_index"] for item in top10])

        print("\nRelevant chunk positions:")
        print(relevant_positions)

        print("\nReranking time:", round(elapsed, 4), "seconds")

        results[name] = {
            "question": question,
            "top5": [item["chunk_index"] for item in top5],
            "top10": [item["chunk_index"] for item in top10],
            "relevant_positions": relevant_positions,
            "reranking_time": round(elapsed, 4),
            "ranked_results": ranked
        }

    # ======================================
    # SAVE RESULTS
    # ======================================

    output = {
        "document": "Sample.pdf",
        "candidate_count": len(candidates),
        "relevant_chunks": sorted(RELEVANT_CHUNKS),
        "results": results
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\n" + "=" * 75)
    print("EXPERIMENT COMPLETED")
    print("=" * 75)

    print("Results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
