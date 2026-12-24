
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

CANDIDATE_K = 75
METRIC_K = 10
FINAL_K = 5

DOCUMENT_NAME = "Sample.pdf"

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# ==================================================
# LOAD DOCUMENT
# ==================================================

def load_document():

    for file_path in DOCUMENTS_DIR.glob("*.pkl"):

        with open(file_path, "rb") as file:
            document = pickle.load(file)

        if document["filename"] == DOCUMENT_NAME:
            print("Loaded document:", document["filename"])
            print("Total chunks:", len(document["chunks"]))

            return document

    raise FileNotFoundError(
        f"{DOCUMENT_NAME} not found in {DOCUMENTS_DIR}"
    )


# ==================================================
# METRICS
# ==================================================

def precision_at_k(retrieved, relevant, k):

    retrieved = retrieved[:k]

    if not retrieved:
        return 0.0

    relevant_retrieved = sum(
        index in relevant for index in retrieved
    )

    return relevant_retrieved / k


def recall_at_k(retrieved, relevant, k):

    if not relevant:
        return 0.0

    relevant_retrieved = sum(
        index in relevant for index in retrieved[:k]
    )

    return relevant_retrieved / len(relevant)


def reciprocal_rank(retrieved, relevant, k=METRIC_K):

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
# SINGLE-QUERY HYBRID RETRIEVAL
# ==================================================

def single_query_retrieval(
    question,
    chunks,
    embeddings,
    model
):

    start = time.perf_counter()

    results = hybrid_retrieve(
        query=question,
        chunks=chunks,
        embeddings=embeddings,
        model=model,
        top_k=METRIC_K
    )

    elapsed = time.perf_counter() - start

    retrieved = [
        result["chunk_index"]
        for result in results
    ]

    return retrieved, elapsed


# ==================================================
# MULTI-QUERY RRF AGGREGATION
# ==================================================

def multi_query_retrieval(
    question,
    expanded_queries,
    chunks,
    embeddings,
    model
):

    start = time.perf_counter()

    candidates = {}

    for expanded_query in expanded_queries:

        results = hybrid_retrieve(
            query=expanded_query,
            chunks=chunks,
            embeddings=embeddings,
            model=model,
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

    elapsed = time.perf_counter() - start

    return ranked_candidates, elapsed


# ==================================================
# CROSS-ENCODER RERANKING
# ==================================================

def rerank_candidates(
    question,
    candidates,
    reranker
):

    start = time.perf_counter()

    pairs = [
        [question, candidate["text"]]
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    for candidate, score in zip(candidates, scores):

        candidate["rerank_score"] = float(score)

    ranked_candidates = sorted(
        candidates,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    elapsed = time.perf_counter() - start

    return ranked_candidates, elapsed


# ==================================================
# MAIN EVALUATION
# ==================================================

def main():

    print("\n========== LOADING DATASET ==========")

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]

    print("Document:", dataset["document"])
    print("Total evaluation questions:", len(questions))

    document = load_document()

    chunks = document["chunks"]
    embeddings = document["embeddings"]

    print("\n========== LOADING MODELS ==========")

    model = load_embedding_model()

    reranker = CrossEncoder(RERANKER_NAME)

    print("\nModels loaded successfully.")

    # Metrics collected for each retrieval configuration.
    configurations = {
        "Single-query hybrid": [],
        "Multi-query RRF": [],
        "Full pipeline": []
    }

    detailed_results = []

    # ==================================================
    # QUESTION LOOP
    # ==================================================

    for question_data in questions:

        question_id = question_data["id"]
        question = question_data["question"]

        relevant = set(
            question_data["relevant_chunks"]
        )

        print("\n" + "=" * 65)
        print(question_id, "|", question)
        print("Relevant chunks:", sorted(relevant))
        print("=" * 65)

        # ----------------------------------------------
        # 1. SINGLE-QUERY HYBRID
        # ----------------------------------------------

        single_results, single_time = single_query_retrieval(
            question,
            chunks,
            embeddings,
            model
        )

        single_metrics = calculate_metrics(
            single_results,
            relevant
        )

        configurations["Single-query hybrid"].append(
            single_metrics
        )

        # ----------------------------------------------
        # 2. QUERY EXPANSION
        # ----------------------------------------------

        expansion_start = time.perf_counter()

        expanded_queries = expand_query(question)

        expansion_time = (
            time.perf_counter() - expansion_start
        )

        print("\nExpanded queries:")

        for query in expanded_queries:
            print("-", query)

        # ----------------------------------------------
        # 3. MULTI-QUERY RRF
        # ----------------------------------------------

        candidates, multi_time = multi_query_retrieval(
            question,
            expanded_queries,
            chunks,
            embeddings,
            model
        )

        multi_results = [
            candidate["chunk_index"]
            for candidate in candidates[:METRIC_K]
        ]

        multi_metrics = calculate_metrics(
            multi_results,
            relevant
        )

        configurations["Multi-query RRF"].append(
            multi_metrics
        )

        # ----------------------------------------------
        # 4. CROSS-ENCODER RERANKING
        # ----------------------------------------------

        reranked, rerank_time = rerank_candidates(
            question,
            candidates,
            reranker
        )

        final_results = [
            candidate["chunk_index"]
            for candidate in reranked[:METRIC_K]
        ]

        full_metrics = calculate_metrics(
            final_results,
            relevant
        )

        configurations["Full pipeline"].append(
            full_metrics
        )

        # ----------------------------------------------
        # RESULTS FOR THIS QUESTION
        # ----------------------------------------------

        print("\nSingle-query hybrid:", single_results)

        print("Multi-query RRF:", multi_results)

        print("Full pipeline:", final_results)

        print("\nMetrics:")

        print("Single-query:", single_metrics)
        print("Multi-query:", multi_metrics)
        print("Full pipeline:", full_metrics)

        print("\nLatency:")

        print(f"Single-query: {single_time:.3f}s")

        print(
            f"Multi-query: "
            f"{expansion_time + multi_time:.3f}s"
        )

        print(
            f"Full pipeline: "
            f"{expansion_time + multi_time + rerank_time:.3f}s"
        )

        detailed_results.append({
            "id": question_id,
            "question": question,
            "relevant_chunks": sorted(relevant),

            "single_query": {
                "retrieved_chunks": single_results,
                "metrics": single_metrics,
                "latency_seconds": round(single_time, 4)
            },

            "multi_query": {
                "expanded_queries": expanded_queries,
                "retrieved_chunks": multi_results,
                "metrics": multi_metrics,
                "latency_seconds": round(
                    expansion_time + multi_time, 4
                )
            },

            "full_pipeline": {
                "retrieved_chunks": final_results,
                "metrics": full_metrics,
                "latency_seconds": round(
                    expansion_time + multi_time + rerank_time,
                    4
                )
            }
        })

    # ==================================================
    # FINAL AVERAGE METRICS
    # ==================================================

    print("\n\n" + "=" * 75)
    print("FINAL RETRIEVAL PERFORMANCE COMPARISON")
    print("=" * 75)

    metric_names = [
        "precision@5",
        "recall@5",
        "recall@10",
        "mrr@10"
    ]

    averages = {}

    for name, results in configurations.items():

        averages[name] = {}

        for metric in metric_names:

            values = [
                result[metric]
                for result in results
            ]

            averages[name][metric] = float(
                np.mean(values)
            )

    print(
        f"\n{'Configuration':<25}"
        f"{'P@5':<12}"
        f"{'R@5':<12}"
        f"{'R@10':<12}"
        f"{'MRR@10':<12}"
    )

    print("-" * 73)

    for name, metrics in averages.items():

        print(
            f"{name:<25}"
            f"{metrics['precision@5']:<12.4f}"
            f"{metrics['recall@5']:<12.4f}"
            f"{metrics['recall@10']:<12.4f}"
            f"{metrics['mrr@10']:<12.4f}"
        )

    print("=" * 75)

    # ==================================================
    # SAVE RESULTS
    # ==================================================

    report = {
        "document": dataset["document"],
        "total_questions": len(questions),
        "candidate_k": CANDIDATE_K,
        "averages": averages,
        "details": detailed_results
    }

    output_path = BASE_DIR / "evaluation" / "results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nEvaluation completed.")
    print("Results saved to:", output_path)


if __name__ == "__main__":
    main()
