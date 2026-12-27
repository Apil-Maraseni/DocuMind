
import json
import pickle
from pathlib import Path

from sentence_transformers import CrossEncoder

from src.embeddings import load_embedding_model
from src.hybrid_retriever import hybrid_retrieve


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "evaluation" / "dataset.json"
DOCUMENTS_DIR = BASE_DIR / "data" / "processed" / "documents"

CACHE_PATH = BASE_DIR / "evaluation" / "automatic_fallback_cache.json"

OUTPUT_PATH = (
    BASE_DIR / "evaluation" / "fallback_selection_comparison.json"
)

DOCUMENT_FILENAME = "Sample.pdf"

CANDIDATE_K = 75
FINAL_K = 5
METRIC_K = 10

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Combined strategy: allow fallback to have a slightly lower
# top score if it provides a better separation between candidates.
TOP_SCORE_TOLERANCE = 0.5


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_cache():

    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            f"Cache file not found: {CACHE_PATH}"
        )

    with open(CACHE_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_document():

    matching_documents = []

    for path in DOCUMENTS_DIR.glob("*.pkl"):

        try:
            with open(path, "rb") as file:
                document = pickle.load(file)

            if (
                isinstance(document, dict)
                and document.get("filename") == DOCUMENT_FILENAME
            ):
                matching_documents.append(document)

        except Exception as error:
            print(f"Could not load {path.name}: {error}")

    if not matching_documents:
        raise FileNotFoundError(
            f"{DOCUMENT_FILENAME} not found."
        )

    document = max(
        matching_documents,
        key=lambda item: len(item.get("chunks", []))
    )

    print("Loaded:", document["filename"])
    print("Total chunks:", len(document["chunks"]))

    return document


# ============================================================
# CANDIDATE RETRIEVAL
# Uses the cached production-equivalent expanded queries.
# ============================================================

def retrieve_candidates(
    question,
    document,
    embedding_model,
    expanded_queries
):

    candidates = {}

    for expanded_query in expanded_queries:

        results = hybrid_retrieve(
            query=expanded_query,
            chunks=document["chunks"],
            embeddings=document["embeddings"],
            model=embedding_model,
            top_k=CANDIDATE_K
        )

        for result in results:

            chunk_index = result["chunk_index"]

            if chunk_index not in candidates:

                enriched = result.copy()
                enriched["retrieval_evidence"] = []

                candidates[chunk_index] = enriched

            candidates[chunk_index]["retrieval_evidence"].append({
                "query": expanded_query,
                "rrf_score": result["rrf_score"],
                "cosine_similarity": result["cosine_similarity"]
            })

    candidates = list(candidates.values())

    for candidate in candidates:

        evidence = candidate["retrieval_evidence"]

        candidate["aggregated_rrf_score"] = sum(
            item["rrf_score"] for item in evidence
        )

        candidate["query_match_count"] = len(evidence)

    return candidates


# ============================================================
# RERANKING
# ============================================================

def rerank_candidates(question, candidates, reranker):

    if not candidates:
        return []

    pairs = [
        [question, candidate["text"]]
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    ranked = []

    for candidate, score in zip(candidates, scores):

        item = candidate.copy()
        item["rerank_score"] = float(score)

        ranked.append(item)

    ranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return ranked


# ============================================================
# RERANKING SCORE ANALYSIS
# ============================================================

def get_score_statistics(ranked):

    if not ranked:
        return {
            "top_score": float("-inf"),
            "second_score": float("-inf"),
            "margin": float("-inf")
        }

    top_score = ranked[0]["rerank_score"]

    second_score = (
        ranked[1]["rerank_score"]
        if len(ranked) > 1
        else top_score
    )

    margin = top_score - second_score

    return {
        "top_score": top_score,
        "second_score": second_score,
        "margin": margin
    }


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(ranked, relevant_chunks):

    relevant_set = {
        str(index) for index in relevant_chunks
    }

    top5 = ranked[:FINAL_K]
    top10 = ranked[:METRIC_K]

    hits5 = sum(
        str(item["chunk_index"]) in relevant_set
        for item in top5
    )

    hits10 = sum(
        str(item["chunk_index"]) in relevant_set
        for item in top10
    )

    precision5 = hits5 / FINAL_K

    recall5 = (
        hits5 / len(relevant_set)
        if relevant_set else 0.0
    )

    recall10 = (
        hits10 / len(relevant_set)
        if relevant_set else 0.0
    )

    relevant_ranks = []

    for rank, item in enumerate(ranked, start=1):

        if str(item["chunk_index"]) in relevant_set:
            relevant_ranks.append(rank)

    first_rank = (
        min(relevant_ranks)
        if relevant_ranks else None
    )

    reciprocal_rank = (
        1 / first_rank
        if first_rank is not None and first_rank <= METRIC_K
        else 0.0
    )

    return {
        "precision_at_5": precision5,
        "recall_at_5": recall5,
        "recall_at_10": recall10,
        "mrr_at_10": reciprocal_rank,
        "relevant_ranks": relevant_ranks
    }


def aggregate_metrics(results):

    total = len(results)

    if total == 0:
        return {}

    return {
        "precision_at_5": sum(
            item["precision_at_5"] for item in results
        ) / total,

        "recall_at_5": sum(
            item["recall_at_5"] for item in results
        ) / total,

        "recall_at_10": sum(
            item["recall_at_10"] for item in results
        ) / total,

        "mrr_at_10": sum(
            item["mrr_at_10"] for item in results
        ) / total
    }


# ============================================================
# SELECTION STRATEGIES
# ============================================================

def select_original(
    original_ranking,
    fallback_ranking,
    original_stats,
    fallback_stats
):

    return original_ranking, "original"


def select_current(
    original_ranking,
    fallback_ranking,
    original_stats,
    fallback_stats
):

    if (
        fallback_stats["top_score"]
        > original_stats["top_score"]
    ):
        return fallback_ranking, "fallback"

    return original_ranking, "original"


def select_margin(
    original_ranking,
    fallback_ranking,
    original_stats,
    fallback_stats
):

    if (
        fallback_stats["margin"]
        > original_stats["margin"]
    ):
        return fallback_ranking, "fallback"

    return original_ranking, "original"


def select_combined(
    original_ranking,
    fallback_ranking,
    original_stats,
    fallback_stats
):

    top_score_condition = (
        fallback_stats["top_score"]
        >= original_stats["top_score"] - TOP_SCORE_TOLERANCE
    )

    margin_condition = (
        fallback_stats["margin"]
        > original_stats["margin"]
    )

    if top_score_condition and margin_condition:
        return fallback_ranking, "fallback"

    return original_ranking, "original"


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    dataset = load_dataset()
    cache = load_cache()

    questions = dataset["questions"]

    expanded_cache = cache.get("expanded_queries", {})
    fallback_cache = cache.get("fallback_questions", {})

    print("Total questions:", len(questions))

    document = load_document()

    print("\nLoading models...")

    embedding_model = load_embedding_model()
    reranker = CrossEncoder(RERANKER_NAME)

    # Warm-up
    embedding_model.encode(["Warm-up query."])

    reranker.predict([
        ["Warm-up question.", "Warm-up document."]
    ])

    strategies = {
        "Original": select_original,
        "Current": select_current,
        "Margin-based": select_margin,
        "Combined": select_combined
    }

    strategy_results = {
        name: [] for name in strategies
    }

    strategy_selections = {
        name: 0 for name in strategies
    }

    detailed_results = []

    # ========================================================
    # QUESTION LOOP
    # ========================================================

    for position, item in enumerate(questions, start=1):

        question_id = item["id"]
        question = item["question"]
        relevant_chunks = item["relevant_chunks"]

        print("\n" + "=" * 70)
        print(
            f"{position}/{len(questions)} | "
            f"{question_id}: {question}"
        )
        print("=" * 70)

        # ----------------------------------------------------
        # Retrieve cached queries
        # ----------------------------------------------------

        if question not in expanded_cache:
            raise KeyError(
                f"Missing expanded query cache for {question_id}. "
                "Run compare_automatic_fallback.py first."
            )

        if question not in fallback_cache:
            raise KeyError(
                f"Missing fallback cache for {question_id}. "
                "Run compare_automatic_fallback.py first."
            )

        expanded_queries = expanded_cache[question]

        fallback_question = fallback_cache[question]

        if not expanded_queries:
            expanded_queries = [question]

        # ----------------------------------------------------
        # Candidate retrieval
        # ----------------------------------------------------

        candidates = retrieve_candidates(
            question,
            document,
            embedding_model,
            expanded_queries
        )

        candidate_indices = {
            str(candidate["chunk_index"])
            for candidate in candidates
        }

        relevant_set = {
            str(index) for index in relevant_chunks
        }

        candidate_recall = (
            len(candidate_indices.intersection(relevant_set))
            / len(relevant_set)
            if relevant_set else 0.0
        )

        print("Candidate pool:", len(candidates))
        print(f"Candidate recall: {candidate_recall:.4f}")

        # ----------------------------------------------------
        # Original and fallback rankings
        # ----------------------------------------------------

        original_ranking = rerank_candidates(
            question,
            candidates,
            reranker
        )

        fallback_ranking = rerank_candidates(
            fallback_question,
            candidates,
            reranker
        )

        original_stats = get_score_statistics(
            original_ranking
        )

        fallback_stats = get_score_statistics(
            fallback_ranking
        )

        print("\nOriginal score statistics:")
        print(original_stats)

        print("\nFallback score statistics:")
        print(fallback_stats)

        # ----------------------------------------------------
        # Apply each selection strategy
        # ----------------------------------------------------

        question_details = {
            "question_id": question_id,
            "question": question,
            "fallback_question": fallback_question,
            "candidate_pool_size": len(candidates),
            "candidate_recall": candidate_recall,
            "original_scores": original_stats,
            "fallback_scores": fallback_stats,
            "strategies": {}
        }

        for strategy_name, selector in strategies.items():

            selected_ranking, decision = selector(
                original_ranking,
                fallback_ranking,
                original_stats,
                fallback_stats
            )

            metrics = calculate_metrics(
                selected_ranking,
                relevant_chunks
            )

            strategy_results[strategy_name].append(metrics)

            if decision == "fallback":
                strategy_selections[strategy_name] += 1

            question_details["strategies"][strategy_name] = {
                "decision": decision,
                "metrics": metrics
            }

            print(
                f"{strategy_name:<15} "
                f"Decision: {decision:<9} "
                f"MRR@10: {metrics['mrr_at_10']:.4f} "
                f"Relevant ranks: {metrics['relevant_ranks']}"
            )

        detailed_results.append(question_details)

    # ========================================================
    # AGGREGATE RESULTS
    # ========================================================

    aggregate_results = {
        name: aggregate_metrics(results)
        for name, results in strategy_results.items()
    }

    print("\n" + "=" * 100)
    print("FALLBACK SELECTION STRATEGY COMPARISON")
    print("=" * 100)

    print(
        f"\n{'Strategy':<18}"
        f"{'P@5':<12}"
        f"{'R@5':<12}"
        f"{'R@10':<12}"
        f"{'MRR@10':<12}"
        f"{'Fallbacks':<12}"
    )

    print("-" * 78)

    for name, metrics in aggregate_results.items():

        print(
            f"{name:<18}"
            f"{metrics['precision_at_5']:<12.4f}"
            f"{metrics['recall_at_5']:<12.4f}"
            f"{metrics['recall_at_10']:<12.4f}"
            f"{metrics['mrr_at_10']:<12.4f}"
            f"{strategy_selections[name]:<12}"
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    output = {
        "configuration": {
            "document": DOCUMENT_FILENAME,
            "total_questions": len(questions),
            "candidate_k_per_query": CANDIDATE_K,
            "reranker": RERANKER_NAME,
            "top_score_tolerance": TOP_SCORE_TOLERANCE,
            "retrieval": "cached_production_equivalent_multi_query_rrf"
        },
        "aggregate_results": aggregate_results,
        "fallback_selections": strategy_selections,
        "details": detailed_results
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
