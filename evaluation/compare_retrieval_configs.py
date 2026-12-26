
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

OUTPUT_PATH = (
    BASE_DIR
    / "evaluation"
    / "retrieval_config_comparison.json"
)

DOCUMENT_NAME = "Sample.pdf"

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_DEPTHS = [25, 50, 75, 100]

METRIC_K = 10

FINAL_K = 5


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

    hits = sum(
        index in relevant
        for index in retrieved[:k]
    )

    return hits / k


def recall_at_k(retrieved, relevant, k):

    if not relevant:
        return 0.0

    hits = sum(
        index in relevant
        for index in retrieved[:k]
    )

    return hits / len(relevant)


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


def calculate_candidate_recall(candidates, relevant):

    candidate_indices = {
        candidate["chunk_index"]
        for candidate in candidates
    }

    if not relevant:
        return 0.0

    return (
        len(relevant.intersection(candidate_indices))
        / len(relevant)
    )


# ==================================================
# CANDIDATE RETRIEVAL
# ==================================================

def retrieve_candidates(
    queries,
    chunks,
    embeddings,
    model,
    candidate_k
):

    start = time.perf_counter()

    candidates = {}

    for query in queries:

        results = hybrid_retrieve(
            query=query,
            chunks=chunks,
            embeddings=embeddings,
            model=model,
            top_k=candidate_k
        )

        for result in results:

            chunk_index = result["chunk_index"]

            if chunk_index not in candidates:

                candidates[chunk_index] = {
                    "chunk_index": chunk_index,
                    "text": result["text"],
                    "rrf_score": 0.0,
                    "retrieval_evidence": []
                }

            candidates[chunk_index]["rrf_score"] += (
                result["rrf_score"]
            )

            candidates[chunk_index]["retrieval_evidence"].append({
                "query": query,
                "rrf_score": float(result["rrf_score"]),
                "cosine_similarity": float(
                    result["cosine_similarity"]
                )
            })

    ranked_candidates = sorted(
        candidates.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    for rank, candidate in enumerate(
        ranked_candidates, start=1
    ):

        candidate["rrf_rank"] = rank

    retrieval_time = time.perf_counter() - start

    return ranked_candidates, retrieval_time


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

    ranked_candidates = []

    for candidate, score in zip(candidates, scores):

        updated = candidate.copy()

        updated["rerank_score"] = float(score)

        ranked_candidates.append(updated)

    ranked_candidates.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    for rank, candidate in enumerate(
        ranked_candidates, start=1
    ):

        candidate["rerank_rank"] = rank

    rerank_time = time.perf_counter() - start

    return ranked_candidates, rerank_time


# ==================================================
# RUN ONE CONFIGURATION
# ==================================================

def evaluate_configuration(
    question,
    relevant,
    queries,
    candidate_k,
    chunks,
    embeddings,
    model,
    reranker,
    expansion_time
):

    candidates, retrieval_time = retrieve_candidates(
        queries=queries,
        chunks=chunks,
        embeddings=embeddings,
        model=model,
        candidate_k=candidate_k
    )

    candidate_recall = calculate_candidate_recall(
        candidates,
        relevant
    )

    reranked, rerank_time = rerank_candidates(
        question,
        candidates,
        reranker
    )

    retrieved_top10 = [
        candidate["chunk_index"]
        for candidate in reranked[:METRIC_K]
    ]

    retrieved_top5 = [
        candidate["chunk_index"]
        for candidate in reranked[:FINAL_K]
    ]

    metrics = calculate_metrics(
        retrieved_top10,
        relevant
    )

    relevant_positions = []

    for candidate in reranked:

        if candidate["chunk_index"] in relevant:

            relevant_positions.append({
                "chunk_index": candidate["chunk_index"],
                "rank": candidate["rerank_rank"],
                "score": candidate["rerank_score"]
            })

    total_time = (
        expansion_time
        + retrieval_time
        + rerank_time
    )

    return {

        "query_count": len(queries),

        "candidate_depth_per_query": candidate_k,

        "candidate_pool_size": len(candidates),

        "candidate_recall": candidate_recall,

        "retrieved_top5": retrieved_top5,

        "retrieved_top10": retrieved_top10,

        "metrics": metrics,

        "relevant_positions": relevant_positions,

        "expansion_time_seconds": round(
            expansion_time, 4
        ),

        "retrieval_time_seconds": round(
            retrieval_time, 4
        ),

        "reranking_time_seconds": round(
            rerank_time, 4
        ),

        "total_time_seconds": round(
            total_time, 4
        )
    }


# ==================================================
# MODEL WARM-UP
# ==================================================

def warmup_models(model, reranker):

    print("\n========== MODEL WARM-UP ==========")

    model.encode(
        ["This is a warm-up query."],
        convert_to_numpy=True
    )

    reranker.predict([
        [
            "This is a warm-up question.",
            "This is a warm-up document."
        ]
    ])

    print("Warm-up completed.")


# ==================================================
# EXPERIMENT CONFIGURATIONS
# ==================================================

def get_configurations():

    configurations = {}

    # Experiment A:
    # Expanded queries with different candidate depths.

    for depth in CANDIDATE_DEPTHS:

        configurations[f"Expanded_K{depth}"] = {
            "query_type": "expanded",
            "candidate_k": depth
        }

    # Experiment B:
    # Original query only, candidate depth 75.

    configurations["Original_K75"] = {
        "query_type": "original",
        "candidate_k": 75
    }

    # Expanded_K75 already represents:
    # Original query + three expanded queries at depth 75.

    return configurations


# ==================================================
# MAIN
# ==================================================

def main():

    print("\n========== LOADING DATASET ==========")

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]

    print("Document:", dataset["document"])
    print("Total questions:", len(questions))

    # ----------------------------------------------
    # LOAD DOCUMENT
    # ----------------------------------------------

    document = load_document()

    chunks = document["chunks"]
    embeddings = document["embeddings"]

    # ----------------------------------------------
    # LOAD MODELS
    # ----------------------------------------------

    print("\n========== LOADING MODELS ==========")

    model = load_embedding_model()

    reranker = CrossEncoder(RERANKER_NAME)

    print("Models loaded successfully.")

    warmup_models(model, reranker)

    configurations = get_configurations()

    # Each configuration stores one result per question.

    all_results = {
        name: []
        for name in configurations
    }

    # ----------------------------------------------
    # QUESTION LOOP
    # ----------------------------------------------

    for question_data in questions:

        question_id = question_data["id"]
        question = question_data["question"]

        relevant = set(
            question_data["relevant_chunks"]
        )

        print("\n" + "=" * 80)
        print(question_id, "|", question)
        print("Relevant chunks:", sorted(relevant))
        print("=" * 80)

        # ------------------------------------------
        # QUERY EXPANSION
        # ------------------------------------------

        expansion_start = time.perf_counter()

        expanded_queries = expand_query(question)

        expansion_time = (
            time.perf_counter() - expansion_start
        )

        print("\nExpanded queries:")

        for query in expanded_queries:
            print("-", query)

        # ------------------------------------------
        # CACHE IDENTICAL CONFIGURATIONS
        # ------------------------------------------

        cache = {}

        for config_name, config in configurations.items():

            query_type = config["query_type"]
            candidate_k = config["candidate_k"]

            if query_type == "original":

                queries = [question]
                current_expansion_time = 0.0

            else:

                queries = expanded_queries
                current_expansion_time = expansion_time

            cache_key = (
                query_type,
                candidate_k
            )

            # Run each unique configuration only once.

            if cache_key not in cache:

                print("\nRunning:", config_name)

                result = evaluate_configuration(
                    question=question,
                    relevant=relevant,
                    queries=queries,
                    candidate_k=candidate_k,
                    chunks=chunks,
                    embeddings=embeddings,
                    model=model,
                    reranker=reranker,
                    expansion_time=current_expansion_time
                )

                cache[cache_key] = result

            result = cache[cache_key]

            all_results[config_name].append({
                "id": question_id,
                "question": question,
                "relevant_chunks": sorted(relevant),
                **result
            })

            print(
                config_name,
                "| Candidates:", result["candidate_pool_size"],
                "| Candidate Recall:", round(
                    result["candidate_recall"], 4
                ),
                "| MRR:", round(
                    result["metrics"]["mrr@10"], 4
                )
            )

            print(
                "Relevant positions:",
                result["relevant_positions"]
            )

    # ==================================================
    # FINAL AVERAGE METRICS
    # ==================================================

    print("\n\n" + "=" * 100)
    print("FINAL RETRIEVAL CONFIGURATION COMPARISON")
    print("=" * 100)

    averages = {}

    metric_names = [
        "precision@5",
        "recall@5",
        "recall@10",
        "mrr@10"
    ]

    print(
        f"\n{'Configuration':<20}"
        f"{'Cand. Recall':<15}"
        f"{'P@5':<10}"
        f"{'R@5':<10}"
        f"{'R@10':<10}"
        f"{'MRR@10':<10}"
        f"{'Pool Size':<12}"
        f"{'Total Time':<12}"
    )

    print("-" * 100)

    for config_name, results in all_results.items():

        averages[config_name] = {}

        for metric in metric_names:

            values = [
                result["metrics"][metric]
                for result in results
            ]

            averages[config_name][metric] = float(
                np.mean(values)
            )

        averages[config_name]["candidate_recall"] = float(
            np.mean([
                result["candidate_recall"]
                for result in results
            ])
        )

        averages[config_name]["average_pool_size"] = float(
            np.mean([
                result["candidate_pool_size"]
                for result in results
            ])
        )

        averages[config_name]["average_retrieval_time"] = float(
            np.mean([
                result["retrieval_time_seconds"]
                for result in results
            ])
        )

        averages[config_name]["average_reranking_time"] = float(
            np.mean([
                result["reranking_time_seconds"]
                for result in results
            ])
        )

        averages[config_name]["average_total_time"] = float(
            np.mean([
                result["total_time_seconds"]
                for result in results
            ])
        )

        metrics = averages[config_name]

        print(
            f"{config_name:<20}"
            f"{metrics['candidate_recall']:<15.4f}"
            f"{metrics['precision@5']:<10.4f}"
            f"{metrics['recall@5']:<10.4f}"
            f"{metrics['recall@10']:<10.4f}"
            f"{metrics['mrr@10']:<10.4f}"
            f"{metrics['average_pool_size']:<12.2f}"
            f"{metrics['average_total_time']:<12.3f}"
        )

    print("=" * 100)

    # ==================================================
    # Q15 AND Q16 INSPECTION
    # ==================================================

    print("\n========== Q15 / Q16 COMPARISON ==========")

    for config_name, results in all_results.items():

        for result in results:

            if result["id"] in ["Q15", "Q16"]:

                print(
                    "\n",
                    config_name,
                    "|",
                    result["id"]
                )

                print(
                    "Candidate pool:",
                    result["candidate_pool_size"]
                )

                print(
                    "Candidate recall:",
                    result["candidate_recall"]
                )

                print(
                    "Retrieved top 10:",
                    result["retrieved_top10"]
                )

                print(
                    "Relevant positions:",
                    result["relevant_positions"]
                )

    # ==================================================
    # SAVE RESULTS
    # ==================================================

    report = {

        "document": dataset["document"],

        "total_questions": len(questions),

        "reranker": RERANKER_NAME,

        "candidate_depths_tested": CANDIDATE_DEPTHS,

        "configurations": configurations,

        "averages": averages,

        "details": all_results
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nEvaluation completed.")

    print("Results saved to:", OUTPUT_PATH)


# ==================================================
# ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
