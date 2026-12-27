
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
    BASE_DIR / "evaluation" / "reranking_strategy_comparison.json"
)

CANDIDATE_K = 75
METRIC_K = 10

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


def reciprocal_rank(retrieved, relevant, k=METRIC_K):

    for rank, index in enumerate(retrieved[:k], start=1):

        if index in relevant:
            return 1.0 / rank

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
# BUILD FIXED CANDIDATE POOL
# ==================================================

def build_candidate_pool(
    expanded_queries,
    chunks,
    embeddings,
    model
):

    candidates = {}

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

    ranked_candidates = sorted(
        candidates.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    return ranked_candidates


# ==================================================
# STRATEGY 1: ORIGINAL QUESTION
# ==================================================

def rerank_original(
    question,
    candidates,
    reranker
):

    pairs = [
        [question, candidate["text"]]
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    return [
        {
            "chunk_index": candidate["chunk_index"],
            "score": float(score)
        }
        for candidate, score in zip(candidates, scores)
    ]


# ==================================================
# STRATEGY 2: SINGLE REFORMULATION
# ==================================================

def rerank_single_reformulation(
    reformulated_question,
    candidates,
    reranker
):

    pairs = [
        [reformulated_question, candidate["text"]]
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    return [
        {
            "chunk_index": candidate["chunk_index"],
            "score": float(score)
        }
        for candidate, score in zip(candidates, scores)
    ]


# ==================================================
# STRATEGY 3: MULTI-FORMULATION MAX
# ==================================================

def rerank_multi_formulation(
    reformulated_questions,
    candidates,
    reranker
):

    all_scores = []

    for question in reformulated_questions:

        pairs = [
            [question, candidate["text"]]
            for candidate in candidates
        ]

        scores = reranker.predict(pairs)

        all_scores.append(
            np.asarray(scores, dtype=np.float32)
        )

    score_matrix = np.vstack(all_scores)

    # Maximum score across all reformulations.
    maximum_scores = np.max(
        score_matrix,
        axis=0
    )

    return [
        {
            "chunk_index": candidate["chunk_index"],
            "score": float(score)
        }
        for candidate, score in zip(
            candidates,
            maximum_scores
        )
    ]


# ==================================================
# RANK RESULTS
# ==================================================

def sort_results(results):

    return sorted(
        results,
        key=lambda x: x["score"],
        reverse=True
    )


def get_chunk_indices(results):

    return [
        item["chunk_index"]
        for item in results
    ]


def get_relevant_positions(results, relevant):

    positions = []

    for rank, item in enumerate(results, start=1):

        if item["chunk_index"] in relevant:

            positions.append({
                "chunk_index": item["chunk_index"],
                "rank": rank,
                "score": item["score"]
            })

    return positions


# ==================================================
# MAIN EVALUATION
# ==================================================

def main():

    print("\n========== LOADING DATASET ==========")

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]

    print("Document:", dataset["document"])
    print("Evaluation questions:", len(questions))

    document = load_document()

    chunks = document["chunks"]
    embeddings = document["embeddings"]

    print("\n========== LOADING MODELS ==========")

    model = load_embedding_model()

    reranker = CrossEncoder(RERANKER_NAME)

    print("\nModels loaded successfully.")

    # Warm up the reranker.
    reranker.predict([
        ["Test question", "Test candidate chunk"]
    ])

    # ======================================
    # INITIALIZE RESULTS
    # ======================================

    strategy_names = [
        "Original",
        "Single reformulation",
        "Multi-formulation max"
    ]

    metric_names = [
        "precision@5",
        "recall@5",
        "recall@10",
        "mrr@10"
    ]

    all_metrics = {
        name: []
        for name in strategy_names
    }

    latency_results = {
        name: []
        for name in strategy_names
    }

    candidate_recalls = []
    detailed_results = []

    # ======================================
    # QUESTION LOOP
    # ======================================

    for question_data in questions:

        question_id = question_data["id"]
        question = question_data["question"]

        relevant = set(
            question_data["relevant_chunks"]
        )

        print("\n" + "=" * 75)
        print(question_id, "|", question)
        print("Relevant chunks:", sorted(relevant))
        print("=" * 75)

        # ----------------------------------
        # 1. QUERY EXPANSION
        # ----------------------------------

        expansion_start = time.perf_counter()

        expanded_queries = expand_query(question)

        expansion_time = (
            time.perf_counter() - expansion_start
        )

        # Original + generated alternatives.
        reformulated_questions = expanded_queries[1:]

        # Handle expansion failure.
        if not reformulated_questions:
            reformulated_questions = [question]

        print("\nGenerated formulations:")

        for index, query in enumerate(
            reformulated_questions,
            start=1
        ):
            print(f"{index}. {query}")

        # ----------------------------------
        # 2. BUILD FIXED CANDIDATE POOL
        # ----------------------------------

        retrieval_start = time.perf_counter()

        candidates = build_candidate_pool(
            expanded_queries,
            chunks,
            embeddings,
            model
        )

        retrieval_time = (
            time.perf_counter() - retrieval_start
        )

        candidate_indices = {
            item["chunk_index"]
            for item in candidates
        }

        candidate_recall = (
            len(relevant.intersection(candidate_indices))
            / len(relevant)
            if relevant else 0.0
        )

        candidate_recalls.append(candidate_recall)

        print("\nCandidate pool size:", len(candidates))
        print(f"Candidate recall: {candidate_recall:.4f}")

        # ----------------------------------
        # 3. ORIGINAL RERANKING
        # ----------------------------------

        start = time.perf_counter()

        original_results = sort_results(
            rerank_original(
                question,
                candidates,
                reranker
            )
        )

        original_time = time.perf_counter() - start

        # ----------------------------------
        # 4. SINGLE REFORMULATION
        # ----------------------------------

        single_question = reformulated_questions[0]

        start = time.perf_counter()

        single_results = sort_results(
            rerank_single_reformulation(
                single_question,
                candidates,
                reranker
            )
        )

        single_time = time.perf_counter() - start

        # ----------------------------------
        # 5. MULTI-FORMULATION MAX
        # ----------------------------------

        start = time.perf_counter()

        multi_results = sort_results(
            rerank_multi_formulation(
                reformulated_questions,
                candidates,
                reranker
            )
        )

        multi_time = time.perf_counter() - start

        # ----------------------------------
        # 6. CALCULATE METRICS
        # ----------------------------------

        ranked_results = {
            "Original": original_results,
            "Single reformulation": single_results,
            "Multi-formulation max": multi_results
        }

        strategy_times = {
            "Original": original_time,
            "Single reformulation": single_time,
            "Multi-formulation max": multi_time
        }

        question_results = {}

        for name, results in ranked_results.items():

            indices = get_chunk_indices(results)

            metrics = calculate_metrics(
                indices,
                relevant
            )

            all_metrics[name].append(metrics)

            latency_results[name].append(
                strategy_times[name]
            )

            relevant_positions = get_relevant_positions(
                results,
                relevant
            )

            question_results[name] = {
                "metrics": metrics,
                "top5": indices[:5],
                "top10": indices[:10],
                "relevant_positions": relevant_positions,
                "reranking_time": round(
                    strategy_times[name], 4
                )
            }

            print(f"\n{name}:")
            print("Top 5:", indices[:5])
            print("Top 10:", indices[:10])
            print("Relevant positions:", relevant_positions)

            print(
                "Reranking time:",
                round(strategy_times[name], 4),
                "seconds"
            )

        # ----------------------------------
        # 7. SAVE QUESTION DETAILS
        # ----------------------------------

        detailed_results.append({
            "id": question_id,
            "question": question,
            "relevant_chunks": sorted(relevant),
            "expanded_queries": expanded_queries,
            "candidate_pool_size": len(candidates),
            "candidate_recall": candidate_recall,
            "expansion_time": round(expansion_time, 4),
            "retrieval_time": round(retrieval_time, 4),
            "strategies": question_results
        })

    # ======================================
    # FINAL AVERAGE METRICS
    # ======================================

    print("\n\n" + "=" * 100)
    print("FINAL RERANKING STRATEGY COMPARISON")
    print("=" * 100)

    averages = {}

    for name in strategy_names:

        averages[name] = {}

        for metric in metric_names:

            values = [
                result[metric]
                for result in all_metrics[name]
            ]

            averages[name][metric] = float(
                np.mean(values)
            )

    print(
        f"\n{'Strategy':<25}"
        f"{'P@5':<12}"
        f"{'R@5':<12}"
        f"{'R@10':<12}"
        f"{'MRR@10':<12}"
        f"{'Time (s)':<12}"
    )

    print("-" * 85)

    for name in strategy_names:

        metrics = averages[name]

        avg_time = float(
            np.mean(latency_results[name])
        )

        print(
            f"{name:<25}"
            f"{metrics['precision@5']:<12.4f}"
            f"{metrics['recall@5']:<12.4f}"
            f"{metrics['recall@10']:<12.4f}"
            f"{metrics['mrr@10']:<12.4f}"
            f"{avg_time:<12.4f}"
        )

    print("-" * 85)

    print(
        "\nAverage candidate recall:",
        round(float(np.mean(candidate_recalls)), 4)
    )

    # ======================================
    # SAVE RESULTS
    # ======================================

    output = {
        "document": DOCUMENT_NAME,
        "total_questions": len(questions),
        "candidate_k": CANDIDATE_K,
        "reranker": RERANKER_NAME,
        "average_candidate_recall": float(
            np.mean(candidate_recalls)
        ),
        "average_metrics": averages,
        "average_reranking_latency": {
            name: float(np.mean(latency_results[name]))
            for name in strategy_names
        },
        "detailed_results": detailed_results
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nEvaluation completed.")
    print("Results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
