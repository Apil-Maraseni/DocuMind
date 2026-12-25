
import gc
import json
import pickle
import time
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

from src.embeddings import load_embedding_model
from src.hybrid_retriever import hybrid_retrieve
from src.query_expansion import expand_query


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "evaluation" / "dataset.json"
DOCUMENTS_DIR = BASE_DIR / "data" / "processed" / "documents"

OUTPUT_PATH = BASE_DIR / "evaluation" / "reranker_comparison.json"

DOCUMENT_NAME = "Sample.pdf"

CANDIDATE_K = 75
METRIC_K = 10

RERANKER_MODELS = {
    "MiniLM-L6 (Baseline)": (
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ),
    "MiniLM-L12": (
        "cross-encoder/ms-marco-MiniLM-L-12-v2"
    ),
    "BGE-Reranker-Base": (
        "BAAI/bge-reranker-base"
    )
}


# ==================================================
# LOAD DOCUMENT
# ==================================================

def load_document():

    for file_path in DOCUMENTS_DIR.glob("*.pkl"):

        with open(file_path, "rb") as file:
            document = pickle.load(file)

        if document["filename"] == DOCUMENT_NAME:

            print("Loaded:", document["filename"])
            print("Total chunks:", len(document["chunks"]))

            return document

    raise FileNotFoundError(
        f"{DOCUMENT_NAME} not found in {DOCUMENTS_DIR}"
    )


# ==================================================
# METRICS
# ==================================================

def precision_at_k(retrieved, relevant, k):

    return sum(
        index in relevant
        for index in retrieved[:k]
    ) / k


def recall_at_k(retrieved, relevant, k):

    if not relevant:
        return 0.0

    return sum(
        index in relevant
        for index in retrieved[:k]
    ) / len(relevant)


def reciprocal_rank(retrieved, relevant, k=10):

    for rank, index in enumerate(retrieved[:k], start=1):

        if index in relevant:
            return 1 / rank

    return 0.0


def calculate_metrics(retrieved, relevant):

    return {
        "precision@5": precision_at_k(
            retrieved, relevant, 5
        ),
        "recall@5": recall_at_k(
            retrieved, relevant, 5
        ),
        "recall@10": recall_at_k(
            retrieved, relevant, 10
        ),
        "mrr@10": reciprocal_rank(
            retrieved, relevant, 10
        )
    }


# ==================================================
# PREPARE SHARED CANDIDATES
# ==================================================

def prepare_candidates(
    questions,
    chunks,
    embeddings,
    embedding_model
):

    prepared = []

    print("\n========== PREPARING CANDIDATES ==========")

    for question_data in questions:

        question_id = question_data["id"]
        question = question_data["question"]

        relevant = set(
            question_data["relevant_chunks"]
        )

        print(f"\nPreparing {question_id}: {question}")

        # Query expansion is performed only once.
        expanded_queries = expand_query(question)

        print("Expanded queries:", len(expanded_queries))

        candidates = {}

        # Same candidate pool will be used by every reranker.
        for expanded_query in expanded_queries:

            results = hybrid_retrieve(
                query=expanded_query,
                chunks=chunks,
                embeddings=embeddings,
                model=embedding_model,
                top_k=CANDIDATE_K
            )

            for result in results:

                chunk_index = result["chunk_index"]

                if chunk_index not in candidates:

                    candidates[chunk_index] = {
                        "chunk_index": chunk_index,
                        "text": result["text"],
                        "rrf_score": 0.0
                    }

                candidates[chunk_index]["rrf_score"] += (
                    result["rrf_score"]
                )

        ranked_candidates = sorted(
            candidates.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )

        candidate_indices = {
            candidate["chunk_index"]
            for candidate in ranked_candidates
        }

        candidate_recall = (
            len(relevant & candidate_indices) / len(relevant)
            if relevant else 0.0
        )

        print("Candidate pool:", len(ranked_candidates))
        print("Candidate recall:", round(candidate_recall, 4))

        prepared.append({
            "id": question_id,
            "question": question,
            "relevant": relevant,
            "candidates": ranked_candidates,
            "candidate_recall": candidate_recall
        })

    return prepared


# ==================================================
# EVALUATE ONE RERANKER
# ==================================================

def evaluate_reranker(
    display_name,
    model_name,
    prepared_questions
):

    print("\n" + "=" * 75)
    print("LOADING RERANKER:", display_name)
    print("Model:", model_name)
    print("=" * 75)

    reranker = CrossEncoder(model_name)

    # Warm-up to exclude initial model overhead.
    reranker.predict(
        [["warm up question", "warm up document"]],
        show_progress_bar=False
    )

    question_results = []
    metric_values = {
        "precision@5": [],
        "recall@5": [],
        "recall@10": [],
        "mrr@10": []
    }

    total_rerank_time = 0.0

    for item in prepared_questions:

        question = item["question"]
        relevant = item["relevant"]
        candidates = item["candidates"]

        pairs = [
            [question, candidate["text"]]
            for candidate in candidates
        ]

        start = time.perf_counter()

        scores = reranker.predict(
            pairs,
            batch_size=32,
            show_progress_bar=False
        )

        elapsed = time.perf_counter() - start
        total_rerank_time += elapsed

        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: float(x[1]),
            reverse=True
        )

        retrieved = [
            candidate["chunk_index"]
            for candidate, score in ranked[:METRIC_K]
        ]

        metrics = calculate_metrics(
            retrieved,
            relevant
        )

        for metric, value in metrics.items():
            metric_values[metric].append(value)

        relevant_positions = []

        for rank, (candidate, score) in enumerate(
            ranked, start=1
        ):

            if candidate["chunk_index"] in relevant:

                relevant_positions.append({
                    "chunk_index": candidate["chunk_index"],
                    "rank": rank,
                    "score": float(score)
                })

        print("\n", item["id"], "|", question)
        print("Retrieved:", retrieved)
        print("Relevant positions:", relevant_positions)
        print("Metrics:", metrics)
        print(f"Reranking time: {elapsed:.4f}s")

        question_results.append({
            "id": item["id"],
            "question": question,
            "retrieved_chunks": retrieved,
            "relevant_positions": relevant_positions,
            "metrics": metrics,
            "latency_seconds": round(elapsed, 4)
        })

    averages = {
        metric: float(np.mean(values))
        for metric, values in metric_values.items()
    }

    print("\nAVERAGE RESULTS:", display_name)
    print(averages)
    print(f"Total reranking time: {total_rerank_time:.3f}s")

    del reranker
    gc.collect()

    return {
        "model_name": model_name,
        "averages": averages,
        "total_reranking_time": round(total_rerank_time, 4),
        "details": question_results
    }


# ==================================================
# MAIN
# ==================================================

def main():

    print("\n========== LOADING DATASET ==========")

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]

    print("Document:", dataset["document"])
    print("Questions:", len(questions))

    document = load_document()

    chunks = document["chunks"]
    embeddings = document["embeddings"]

    print("\n========== LOADING EMBEDDING MODEL ==========")

    embedding_model = load_embedding_model()

    # Retrieval and query expansion are performed once.
    # Every reranker receives exactly the same candidates.
    prepared_questions = prepare_candidates(
        questions,
        chunks,
        embeddings,
        embedding_model
    )

    del embedding_model
    gc.collect()

    # ==================================================
    # RERANKER COMPARISON
    # ==================================================

    all_results = {}

    for display_name, model_name in RERANKER_MODELS.items():

        result = evaluate_reranker(
            display_name,
            model_name,
            prepared_questions
        )

        all_results[display_name] = result

    # ==================================================
    # FINAL COMPARISON
    # ==================================================

    print("\n\n" + "=" * 85)
    print("FINAL RERANKER COMPARISON")
    print("=" * 85)

    print(
        f"\n{'Model':<28}"
        f"{'P@5':<10}"
        f"{'R@5':<10}"
        f"{'R@10':<10}"
        f"{'MRR@10':<10}"
        f"{'Time(s)':<12}"
    )

    print("-" * 80)

    for name, result in all_results.items():

        metrics = result["averages"]

        print(
            f"{name:<28}"
            f"{metrics['precision@5']:<10.4f}"
            f"{metrics['recall@5']:<10.4f}"
            f"{metrics['recall@10']:<10.4f}"
            f"{metrics['mrr@10']:<10.4f}"
            f"{result['total_reranking_time']:<12.3f}"
        )

    print("=" * 85)

    # ==================================================
    # SAVE RESULTS
    # ==================================================

    report = {
        "document": dataset["document"],
        "total_questions": len(questions),
        "candidate_k": CANDIDATE_K,
        "candidate_recall_average": float(
            np.mean([
                item["candidate_recall"]
                for item in prepared_questions
            ])
        ),
        "results": all_results
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nComparison completed.")
    print("Results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
