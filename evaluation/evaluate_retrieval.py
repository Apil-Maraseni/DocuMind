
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
OUTPUT_PATH = BASE_DIR / "evaluation" / "results.json"

DOCUMENT_NAME = "Sample.pdf"

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_K = 75
METRIC_K = 10
FINAL_K = 5

RERANK_DEPTHS = [30, 50, 75, "all"]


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


# ==================================================
# SINGLE-QUERY RETRIEVAL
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
# MULTI-QUERY RRF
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
                    "rrf_score": 0.0,
                    "retrieval_evidence": []
                }

            candidates[chunk_index]["rrf_score"] += (
                result["rrf_score"]
            )

            candidates[chunk_index]["retrieval_evidence"].append({
                "query": expanded_query,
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

        if candidate is None:

            diagnostics.append({
                "chunk_index": chunk_index,
                "in_candidate_pool": False,
                "rrf_rank": None,
                "rrf_score": None,
                "rerank_rank": None,
                "rerank_score": None
            })

        else:

            diagnostics.append({
                "chunk_index": chunk_index,
                "in_candidate_pool": True,
                "rrf_rank": candidate["rrf_rank"],
                "rrf_score": float(candidate["rrf_score"]),
                "rerank_rank": reranked_candidate["rerank_rank"],
                "rerank_score": float(
                    reranked_candidate["rerank_score"]
                )
            })

    return diagnostics


# ==================================================
# Q15 TOP-20 INSPECTION
# ==================================================

def inspect_q15(reranked):

    print("\n" + "=" * 80)
    print("Q15: TOP 20 RERANKED CANDIDATES")
    print("=" * 80)

    for candidate in reranked[:20]:

        print(
            f"\nRerank position: {candidate['rerank_rank']} | "
            f"Chunk: {candidate['chunk_index']} | "
            f"Rerank score: {candidate['rerank_score']:.4f} | "
            f"RRF rank: {candidate['rrf_rank']} | "
            f"RRF score: {candidate['rrf_score']:.6f}"
        )

        print("\nChunk text:")
        print(candidate["text"][:700])

        print("-" * 80)


# ==================================================
# RERANKING DEPTH EXPERIMENT
# ==================================================

def run_reranking_depth_experiments(
    question,
    candidates,
    relevant,
    reranker
):

    experiments = {}

    for depth in RERANK_DEPTHS:

        if depth == "all":
            selected = candidates
            label = "all"
        else:
            selected = candidates[:depth]
            label = str(depth)

        reranked, elapsed = rerank_candidates(
            question,
            selected,
            reranker
        )

        retrieved = [
            candidate["chunk_index"]
            for candidate in reranked[:METRIC_K]
        ]

        metrics = calculate_metrics(
            retrieved,
            relevant
        )

        experiments[label] = {
            "candidate_count": len(selected),
            "retrieved_chunks": retrieved,
            "metrics": metrics,
            "latency_seconds": round(elapsed, 4)
        }

        print(f"\nRERANKING DEPTH: {label}")
        print("Candidates:", len(selected))
        print("Retrieved:", retrieved)
        print("Metrics:", metrics)
        print(f"Latency: {elapsed:.4f}s")

        relevant_positions = []

        for candidate in reranked:

            if candidate["chunk_index"] in relevant:

                relevant_positions.append({
                    "chunk_index": candidate["chunk_index"],
                    "rerank_rank": candidate["rerank_rank"],
                    "rerank_score": candidate["rerank_score"]
                })

        print("Relevant chunk positions:", relevant_positions)

    return experiments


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
# MAIN EVALUATION
# ==================================================

def main():

    # ----------------------------------------------
    # LOAD DATASET
    # ----------------------------------------------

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

    # ----------------------------------------------
    # INITIALIZE RESULTS
    # ----------------------------------------------

    configurations = {
        "Single-query hybrid": [],
        "Multi-query RRF": [],
        "Full pipeline": []
    }

    detailed_results = []

    candidate_recalls = []

    single_latencies = []
    multi_latencies = []
    full_latencies = []

    # ----------------------------------------------
    # QUESTION LOOP
    # ----------------------------------------------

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

        # ==========================================
        # 1. SINGLE-QUERY HYBRID
        # ==========================================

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

        single_latencies.append(single_time)

        # ==========================================
        # 2. QUERY EXPANSION
        # ==========================================

        expansion_start = time.perf_counter()

        expanded_queries = expand_query(question)

        expansion_time = (
            time.perf_counter() - expansion_start
        )

        print("\nExpanded queries:")

        for query in expanded_queries:
            print("-", query)

        # ==========================================
        # 3. MULTI-QUERY RRF
        # ==========================================

        candidates, multi_time = multi_query_retrieval(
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

        # ==========================================
        # 4. CANDIDATE RECALL
        # ==========================================

        candidate_indices = {
            candidate["chunk_index"]
            for candidate in candidates
        }

        candidate_recall = (
            len(relevant.intersection(candidate_indices))
            / len(relevant)
            if relevant else 0.0
        )

        candidate_recalls.append(candidate_recall)

        print("\nCandidate pool size:", len(candidates))
        print(f"Candidate recall: {candidate_recall:.4f}")

        # ==========================================
        # 5. FULL RERANKING
        # ==========================================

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

        # ==========================================
        # 6. RELEVANT CHUNK DIAGNOSTICS
        # ==========================================

        relevant_diagnostics = get_relevant_chunk_diagnostics(
            relevant,
            candidates,
            reranked
        )

        print("\nSingle-query hybrid:", single_results)
        print("Multi-query RRF:", multi_results)
        print("Full pipeline:", final_results)
        print("Production top 5:", production_results)

        print("\nRelevant chunk diagnostics:")

        for diagnostic in relevant_diagnostics:
            print(diagnostic)

        # ==========================================
        # 7. Q15 TOP-20 INSPECTION
        # ==========================================

        if question_id == "Q15":

            inspect_q15(reranked)

        # ==========================================
        # 8. RERANKING DEPTH EXPERIMENT
        # ==========================================

        depth_experiments = {}

        if question_id == "Q15":

            print("\n" + "=" * 80)
            print("Q15 RERANKING DEPTH EXPERIMENTS")
            print("=" * 80)

            depth_experiments = run_reranking_depth_experiments(
                question,
                candidates,
                relevant,
                reranker
            )

        # ==========================================
        # 9. METRICS
        # ==========================================

        print("\nMetrics:")

        print("Single-query:", single_metrics)
        print("Multi-query:", multi_metrics)
        print("Full pipeline:", full_metrics)

        # ==========================================
        # 10. LATENCY
        # ==========================================

        total_multi_time = (
            expansion_time + multi_time
        )

        total_full_time = (
            expansion_time + multi_time + rerank_time
        )

        multi_latencies.append(total_multi_time)
        full_latencies.append(total_full_time)

        print("\nLatency:")

        print(f"Single-query: {single_time:.3f}s")
        print(f"Multi-query: {total_multi_time:.3f}s")
        print(f"Full pipeline: {total_full_time:.3f}s")

        # ==========================================
        # 11. SAVE QUESTION RESULTS
        # ==========================================

        detailed_results.append({

            "id": question_id,

            "question": question,

            "relevant_chunks": sorted(relevant),

            "candidate_pool_size": len(candidates),

            "candidate_recall": candidate_recall,

            "relevant_chunk_diagnostics": relevant_diagnostics,

            "single_query": {
                "retrieved_chunks": single_results,
                "metrics": single_metrics,
                "latency_seconds": round(single_time, 4)
            },

            "multi_query": {
                "expanded_queries": expanded_queries,
                "retrieved_chunks": multi_results,
                "metrics": multi_metrics,
                "latency_seconds": round(total_multi_time, 4)
            },

            "full_pipeline": {
                "retrieved_chunks": final_results,
                "production_top_5": production_results,
                "metrics": full_metrics,
                "latency_seconds": round(total_full_time, 4)
            },

            "reranking_depth_experiments": depth_experiments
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
    # AVERAGE CANDIDATE RECALL
    # ----------------------------------------------

    average_candidate_recall = float(
        np.mean(candidate_recalls)
    )

    print(
        f"\nAverage candidate recall: "
        f"{average_candidate_recall:.4f}"
    )

    # ----------------------------------------------
    # AVERAGE LATENCY
    # ----------------------------------------------

    average_latencies = {

        "Single-query hybrid": float(
            np.mean(single_latencies)
        ),

        "Multi-query RRF": float(
            np.mean(multi_latencies)
        ),

        "Full pipeline": float(
            np.mean(full_latencies)
        )
    }

    print("\nAverage latency:")

    for name, latency in average_latencies.items():
        print(f"{name}: {latency:.3f}s")

    # ==================================================
    # SAVE RESULTS
    # ==================================================

    report = {

        "document": dataset["document"],

        "total_questions": len(questions),

        "candidate_k": CANDIDATE_K,

        "metric_k": METRIC_K,

        "production_k": FINAL_K,

        "reranking_depths_tested": RERANK_DEPTHS,

        "averages": averages,

        "average_candidate_recall": average_candidate_recall,

        "average_latencies": average_latencies,

        "details": detailed_results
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
