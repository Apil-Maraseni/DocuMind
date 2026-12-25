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

    if not retrieved:
        return 0.0

    relevant_retrieved = sum(
        index in relevant for index in retrieved[:k]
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
            retrieved, relevant, FINAL_K
        ),
        "recall@5": recall_at_k(
            retrieved, relevant, FINAL_K
        ),
        "recall@10": recall_at_k(
            retrieved, relevant, METRIC_K
        ),
        "mrr@10": reciprocal_rank(
            retrieved, relevant, METRIC_K
        )
    }


def calculate_candidate_recall(candidates, relevant):

    if not relevant:
        return 0.0

    candidate_indices = {
        candidate["chunk_index"]
        for candidate in candidates
    }

    retrieved_relevant = relevant.intersection(candidate_indices)

    return len(retrieved_relevant) / len(relevant)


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

    # Preserve the original RRF ranking.
    for rank, candidate in enumerate(
        ranked_candidates, start=1
    ):
        candidate["rrf_rank"] = rank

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

    if not candidates:
        return [], 0.0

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

    # Record final reranking positions.
    for rank, candidate in enumerate(
        ranked_candidates, start=1
    ):
        candidate["rerank_rank"] = rank

    elapsed = time.perf_counter() - start

    return ranked_candidates, elapsed


# ==================================================
# RELEVANT CHUNK DIAGNOSTICS
# ==================================================

def get_relevant_chunk_diagnostics(
    relevant,
    candidates,
    reranked
):

    candidate_lookup = {
        candidate["chunk_index"]: candidate
        for candidate in candidates
    }

    reranked_lookup = {
        candidate["chunk_index"]: candidate
        for candidate in reranked
    }

    diagnostics = []

    for chunk_index in sorted(relevant):

        candidate = candidate_lookup.get(chunk_index)
        reranked_candidate = reranked_lookup.get(chunk_index)

        diagnostics.append({

            "chunk_index": chunk_index,

            "in_candidate_pool": candidate is not None,

            "rrf_rank": (
                candidate["rrf_rank"]
                if candidate else None
            ),

            "rrf_score": (
                candidate["rrf_score"]
                if candidate else None
            ),

            "rerank_rank": (
                reranked_candidate["rerank_rank"]
                if reranked_candidate else None
            ),

            "rerank_score": (
                reranked_candidate["rerank_score"]
                if reranked_candidate else None
            )
        })

    return diagnostics


# ==================================================
# MODEL WARM-UP
# ==================================================

def warmup_models(model, reranker):

    print("\nWarming up models...")

    # Initialize embedding inference.
    model.encode(
        ["This is a warm-up query."],
        convert_to_numpy=True
    )

    # Initialize cross-encoder inference.
    reranker.predict([
        [
            "This is a warm-up question.",
            "This is a warm-up document passage."
        ]
    ])

    print("Model warm-up completed.")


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

    # Validate relevant chunk indices.
    for question_data in questions:

        for index in question_data["relevant_chunks"]:

            if index < 0 or index >= len(chunks):

                raise ValueError(
                    f"Invalid relevant chunk index {index} "
                    f"in {question_data['id']}"
                )

    print("\n========== LOADING MODELS ==========")

    model = load_embedding_model()

    reranker = CrossEncoder(RERANKER_NAME)

    print("\nModels loaded successfully.")

    warmup_models(model, reranker)

    # Metrics collected for each configuration.
    configurations = {
        "Single-query hybrid": [],
        "Multi-query RRF": [],
        "Full pipeline": []
    }

    candidate_recall_scores = []

    detailed_results = []

    # Latency tracking.
    latency_results = {
        "Single-query hybrid": [],
        "Multi-query RRF": [],
        "Full pipeline": []
    }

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
            expanded_queries,
            chunks,
            embeddings,
            model
        )

        candidate_recall = calculate_candidate_recall(
            candidates,
            relevant
        )

        candidate_recall_scores.append(candidate_recall)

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

        production_results = [
            candidate["chunk_index"]
            for candidate in reranked[:FINAL_K]
        ]

        full_metrics = calculate_metrics(
            final_results,
            relevant
        )

        configurations["Full pipeline"].append(
            full_metrics
        )

        # ----------------------------------------------
        # 5. RELEVANT CHUNK DIAGNOSTICS
        # ----------------------------------------------

        chunk_diagnostics = get_relevant_chunk_diagnostics(
            relevant,
            candidates,
            reranked
        )

        # ----------------------------------------------
        # 6. LATENCY
        # ----------------------------------------------

        single_latency = single_time

        multi_latency = (
            expansion_time + multi_time
        )

        full_latency = (
            expansion_time + multi_time + rerank_time
        )

        latency_results["Single-query hybrid"].append(
            single_latency
        )

        latency_results["Multi-query RRF"].append(
            multi_latency
        )

        latency_results["Full pipeline"].append(
            full_latency
        )

        # ----------------------------------------------
        # 7. PRINT RESULTS
        # ----------------------------------------------

        print("\nCandidate pool size:", len(candidates))

        print(
            f"Candidate recall: {candidate_recall:.4f}"
        )

        print("\nSingle-query hybrid:", single_results)

        print("Multi-query RRF:", multi_results)

        print("Full pipeline:", final_results)

        print("Production top 5:", production_results)

        print("\nRelevant chunk diagnostics:")

        for item in chunk_diagnostics:
            print(item)

        print("\nMetrics:")

        print("Single-query:", single_metrics)
        print("Multi-query:", multi_metrics)
        print("Full pipeline:", full_metrics)

        print("\nLatency:")

        print(f"Single-query: {single_latency:.3f}s")
        print(f"Multi-query: {multi_latency:.3f}s")
        print(f"Full pipeline: {full_latency:.3f}s")

        # ----------------------------------------------
        # 8. SAVE QUESTION RESULTS
        # ----------------------------------------------

        detailed_results.append({

            "id": question_id,
            "question": question,
            "relevant_chunks": sorted(relevant),

            "single_query": {
                "retrieved_chunks": single_results,
                "metrics": single_metrics,
                "latency_seconds": round(single_latency, 4)
            },

            "multi_query": {
                "expanded_queries": expanded_queries,
                "retrieved_chunks": multi_results,
                "metrics": multi_metrics,
                "candidate_count": len(candidates),
                "candidate_recall": candidate_recall,
                "latency_seconds": round(multi_latency, 4)
            },

            "full_pipeline": {
                "retrieved_chunks": final_results,
                "production_top_5": production_results,
                "metrics": full_metrics,
                "latency_seconds": round(full_latency, 4)
            },

            "relevant_chunk_diagnostics": chunk_diagnostics

        })

    # ==================================================
    # FINAL AVERAGE METRICS
    # ==================================================

    print("\n\n" + "=" * 85)
    print("FINAL RETRIEVAL PERFORMANCE COMPARISON")
    print("=" * 85)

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

    print("=" * 85)

    # ----------------------------------------------
    # CANDIDATE RECALL
    # ----------------------------------------------

    average_candidate_recall = float(
        np.mean(candidate_recall_scores)
    )

    print(
        "\nAverage candidate recall:",
        f"{average_candidate_recall:.4f}"
    )

    # ----------------------------------------------
    # AVERAGE LATENCY
    # ----------------------------------------------

    average_latencies = {}

    print("\nAverage latency:")

    for name, values in latency_results.items():

        average_latencies[name] = float(
            np.mean(values)
        )

        print(
            f"{name}: "
            f"{average_latencies[name]:.3f}s"
        )

    # ==================================================
    # SAVE RESULTS
    # ==================================================

    report = {

        "document": dataset["document"],

        "total_questions": len(questions),

        "configuration": {
            "candidate_k_per_query": CANDIDATE_K,
            "metric_k": METRIC_K,
            "final_k": FINAL_K,
            "reranker": RERANKER_NAME
        },

        "averages": averages,

        "average_candidate_recall": average_candidate_recall,

        "average_latencies": average_latencies,

        "details": detailed_results
    }

    output_path = BASE_DIR / "evaluation" / "results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nEvaluation completed.")
    print("Results saved to:", output_path)


if __name__ == "__main__":
    main()