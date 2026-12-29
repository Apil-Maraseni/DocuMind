import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

from src.embeddings import load_embedding_model
from src.hybrid_retriever import hybrid_retrieve


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "evaluation"

DATASET_PATH = EVALUATION_DIR / "dataset_expanded.json"

CACHE_PATH = EVALUATION_DIR / "query_expansion_cache.json"

CHUNKS_PATH = EVALUATION_DIR / "sample_chunks.json"

DOCUMENTS_DIR = (
    BASE_DIR / "data" / "processed" / "documents"
)

OUTPUT_PATH = (
    EVALUATION_DIR / "query_expansion_comparison.json"
)

PREVIOUS_RESULTS_PATH = (
    EVALUATION_DIR / "results_expanded.json"
)

DOCUMENT_NAME = "Sample.pdf"

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_K = 75
FINAL_K = 5
METRIC_K = 10

METRIC_NAMES = [
    "precision@5",
    "recall@5",
    "recall@10",
    "mrr@10"
]

CONFIGURATIONS = {
    "Single-query hybrid": "single_query",
    "Multi-query RRF": "multi_query",
    "Single-query + reranker": "single_reranked",
    "Full pipeline": "full_pipeline"
}


# ============================================================
# JSON UTILITIES
# ============================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with open(path, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def json_converter(value):

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    raise TypeError(
        f"Cannot serialize {type(value)}"
    )


def save_json(path, data):

    temporary_path = path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=json_converter,
            allow_nan=False
        )

    os.replace(temporary_path, path)


# ============================================================
# LOAD AND VALIDATE DATASET
# ============================================================

def load_dataset():

    dataset = load_json(DATASET_PATH)

    if dataset["document"] != DOCUMENT_NAME:
        raise ValueError(
            "Unexpected evaluation document."
        )

    questions = dataset["questions"]

    if len(questions) != 75:
        raise ValueError(
            f"Expected 75 questions, found {len(questions)}."
        )

    for position, item in enumerate(questions, start=1):

        expected_id = f"Q{position:02d}"

        if item["id"] != expected_id:
            raise ValueError(
                f"Expected {expected_id}, found {item['id']}."
            )

        relevant = item["relevant_chunks"]

        if (
            not isinstance(relevant, list)
            or not relevant
            or any(type(index) is not int for index in relevant)
        ):
            raise ValueError(
                f"Invalid relevant chunks in {expected_id}."
            )

        if len(relevant) != len(set(relevant)):
            raise ValueError(
                f"Duplicate chunk labels in {expected_id}."
            )

    return dataset


# ============================================================
# LOAD AND VALIDATE QUERY CACHE
# ============================================================

def load_query_cache(questions):

    cache = load_json(CACHE_PATH)

    invalid_questions = []

    for item in questions:

        question = item["question"]

        queries = cache.get(question)

        if (
            not isinstance(queries, list)
            or len(queries) != 4
            or queries[0] != question
            or not all(
                isinstance(query, str) and query.strip()
                for query in queries
            )
        ):

            invalid_questions.append(item["id"])
            continue

        normalized = {
            query.strip().casefold()
            for query in queries
        }

        if len(normalized) != 4:
            invalid_questions.append(item["id"])

    if invalid_questions:

        raise ValueError(
            "Missing or invalid cached expansions for: "
            + ", ".join(invalid_questions)
        )

    print("\n========== QUERY CACHE ==========")
    print("Required questions:", len(questions))
    print("Valid cached expansions:", len(questions))
    print("Additional Gemini requests: 0")
    print("=================================")

    return cache


# ============================================================
# LOAD DOCUMENT
# ============================================================

def load_document():

    exported_chunks = load_json(CHUNKS_PATH)

    matching_documents = []

    for file_path in sorted(DOCUMENTS_DIR.glob("*.pkl")):

        try:

            with open(file_path, "rb") as file:
                document = pickle.load(file)

            if not isinstance(document, dict):
                continue

            if document.get("filename") != DOCUMENT_NAME:
                continue

            chunks = document.get("chunks", [])

            if len(chunks) != len(exported_chunks):
                continue

            if not all(
                chunk["text"] == exported["text"]
                and exported["chunk_index"] == index
                for index, (chunk, exported) in enumerate(
                    zip(chunks, exported_chunks)
                )
            ):
                continue

            if len(chunks) != len(document["embeddings"]):
                continue

            matching_documents.append(
                (file_path, document)
            )

        except Exception as error:

            print(
                f"Skipping {file_path.name}: {error}"
            )

    if not matching_documents:

        raise FileNotFoundError(
            "No processed document matches sample_chunks.json."
        )

    selected_path, document = matching_documents[0]

    print("\n========== DOCUMENT ==========")
    print("Loaded:", document["filename"])
    print("Source:", selected_path.name)
    print("Total chunks:", len(document["chunks"]))
    print("Chunk validation: PASSED")
    print("==============================")

    return document


# ============================================================
# METRICS
# ============================================================

def precision_at_k(retrieved, relevant, k):

    hits = len(
        set(retrieved[:k]).intersection(relevant)
    )

    return hits / k


def recall_at_k(retrieved, relevant, k):

    if not relevant:
        return 0.0

    hits = len(
        set(retrieved[:k]).intersection(relevant)
    )

    return hits / len(relevant)


def reciprocal_rank(retrieved, relevant, k):

    for rank, index in enumerate(
        retrieved[:k],
        start=1
    ):

        if index in relevant:
            return 1 / rank

    return 0.0


def calculate_metrics(retrieved, relevant):

    return {

        "precision@5": precision_at_k(
            retrieved,
            relevant,
            FINAL_K
        ),

        "recall@5": recall_at_k(
            retrieved,
            relevant,
            FINAL_K
        ),

        "recall@10": recall_at_k(
            retrieved,
            relevant,
            METRIC_K
        ),

        "mrr@10": reciprocal_rank(
            retrieved,
            relevant,
            METRIC_K
        )
    }


def calculate_candidate_recall(candidates, relevant):

    candidate_indices = {
        int(candidate["chunk_index"])
        for candidate in candidates
    }

    if not relevant:
        return 0.0

    return (
        len(candidate_indices.intersection(relevant))
        / len(relevant)
    )


# ============================================================
# SINGLE-QUERY HYBRID RETRIEVAL
# ============================================================

def single_query_retrieval(
    question,
    document,
    model
):

    start = time.perf_counter()

    results = hybrid_retrieve(
        query=question,
        chunks=document["chunks"],
        embeddings=document["embeddings"],
        model=model,
        top_k=CANDIDATE_K
    )

    candidates = []

    for result in results:

        candidates.append({

            "chunk_index": int(
                result["chunk_index"]
            ),

            "text": result["text"],

            "rrf_score": float(
                result["rrf_score"]
            )
        })

    elapsed = time.perf_counter() - start

    return candidates, elapsed


# ============================================================
# MULTI-QUERY RRF RETRIEVAL
# ============================================================

def multi_query_retrieval(
    expanded_queries,
    document,
    model
):

    start = time.perf_counter()

    candidates = {}

    for query in expanded_queries:

        results = hybrid_retrieve(
            query=query,
            chunks=document["chunks"],
            embeddings=document["embeddings"],
            model=model,
            top_k=CANDIDATE_K
        )

        for result in results:

            chunk_index = int(result["chunk_index"])

            if chunk_index not in candidates:

                candidates[chunk_index] = {

                    "chunk_index": chunk_index,

                    "text": result["text"],

                    "rrf_score": 0.0,

                    "query_match_count": 0
                }

            candidates[chunk_index]["rrf_score"] += (
                float(result["rrf_score"])
            )

            candidates[chunk_index]["query_match_count"] += 1

    ranked_candidates = sorted(
        candidates.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    elapsed = time.perf_counter() - start

    return ranked_candidates, elapsed


# ============================================================
# CROSS-ENCODER RERANKING
# ============================================================

def rerank_candidates(
    question,
    candidates,
    reranker
):

    if not candidates:
        return [], 0.0

    start = time.perf_counter()

    pairs = [
        [question, candidate["text"]]
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    ranked = []

    for candidate, score in zip(candidates, scores):

        updated = candidate.copy()

        updated["rerank_score"] = float(score)

        ranked.append(updated)

    ranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    elapsed = time.perf_counter() - start

    return ranked, elapsed


# ============================================================
# RANKING UTILITIES
# ============================================================

def extract_indices(ranking):

    return [
        int(candidate["chunk_index"])
        for candidate in ranking
    ]


def get_relevant_ranks(ranking, relevant):

    return {

        str(candidate["chunk_index"]): rank

        for rank, candidate in enumerate(
            ranking,
            start=1
        )

        if candidate["chunk_index"] in relevant
    }


def build_configuration_result(
    ranking,
    relevant,
    latency
):

    indices = extract_indices(ranking)

    return {

        "retrieved_chunks": indices[:METRIC_K],

        "production_top_5": indices[:FINAL_K],

        "relevant_ranks": get_relevant_ranks(
            ranking,
            relevant
        ),

        "metrics": calculate_metrics(
            indices,
            relevant
        ),

        "local_latency_seconds": latency
    }


# ============================================================
# MODEL WARM-UP
# ============================================================

def warmup_models(model, reranker):

    print("\nWarming up models...")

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


# ============================================================
# SINGLE QUESTION EVALUATION
# ============================================================

def evaluate_question(
    item,
    document,
    model,
    reranker,
    cache,
    position
):

    question_id = item["id"]

    question = item["question"]

    relevant = set(
        item["relevant_chunks"]
    )

    expanded_queries = cache[question]

    # --------------------------------------------------------
    # A. SINGLE-QUERY HYBRID
    # --------------------------------------------------------

    single_candidates, single_time = (
        single_query_retrieval(
            question,
            document,
            model
        )
    )

    # --------------------------------------------------------
    # B. MULTI-QUERY RRF
    # --------------------------------------------------------

    multi_candidates, multi_time = (
        multi_query_retrieval(
            expanded_queries,
            document,
            model
        )
    )

    # --------------------------------------------------------
    # C AND D. RERANKING
    #
    # Alternate execution order to reduce timing bias.
    # Both configurations use the original question.
    # --------------------------------------------------------

    if position % 2 == 0:

        single_ranked, single_rerank_time = (
            rerank_candidates(
                question,
                single_candidates,
                reranker
            )
        )

        multi_ranked, multi_rerank_time = (
            rerank_candidates(
                question,
                multi_candidates,
                reranker
            )
        )

    else:

        multi_ranked, multi_rerank_time = (
            rerank_candidates(
                question,
                multi_candidates,
                reranker
            )
        )

        single_ranked, single_rerank_time = (
            rerank_candidates(
                question,
                single_candidates,
                reranker
            )
        )

    # --------------------------------------------------------
    # CANDIDATE RECALL
    # --------------------------------------------------------

    single_candidate_recall = (
        calculate_candidate_recall(
            single_candidates,
            relevant
        )
    )

    multi_candidate_recall = (
        calculate_candidate_recall(
            multi_candidates,
            relevant
        )
    )

    # --------------------------------------------------------
    # CONFIGURATION RESULTS
    # --------------------------------------------------------

    single_result = build_configuration_result(
        single_candidates,
        relevant,
        single_time
    )

    multi_result = build_configuration_result(
        multi_candidates,
        relevant,
        multi_time
    )

    single_reranked_result = build_configuration_result(
        single_ranked,
        relevant,
        single_time + single_rerank_time
    )

    full_result = build_configuration_result(
        multi_ranked,
        relevant,
        multi_time + multi_rerank_time
    )

    # --------------------------------------------------------
    # DISPLAY QUESTION RESULTS
    # --------------------------------------------------------

    print(
        f"Single candidate pool: "
        f"{len(single_candidates)}"
    )

    print(
        f"Multi candidate pool: "
        f"{len(multi_candidates)}"
    )

    print(
        f"Single candidate recall: "
        f"{single_candidate_recall:.4f}"
    )

    print(
        f"Multi candidate recall: "
        f"{multi_candidate_recall:.4f}"
    )

    print(
        "\nSingle-query ranks:",
        single_result["relevant_ranks"]
    )

    print(
        "Multi-query ranks:",
        multi_result["relevant_ranks"]
    )

    print(
        "Single + reranker ranks:",
        single_reranked_result["relevant_ranks"]
    )

    print(
        "Full pipeline ranks:",
        full_result["relevant_ranks"]
    )

    print(
        f"\nSingle + reranker MRR@10: "
        f"{single_reranked_result['metrics']['mrr@10']:.4f}"
    )

    print(
        f"Full pipeline MRR@10: "
        f"{full_result['metrics']['mrr@10']:.4f}"
    )

    # --------------------------------------------------------
    # RETURN STRUCTURED RESULTS
    # --------------------------------------------------------

    return {

        "id": question_id,

        "question": question,

        "relevant_chunks": sorted(relevant),

        "expanded_queries": expanded_queries,

        "question_group": (
            "original"
            if int(question_id[1:]) <= 25
            else "additional"
        ),

        "question_type": (
            "single_chunk"
            if len(relevant) == 1
            else "multi_chunk"
        ),

        "single_candidate_count": len(
            single_candidates
        ),

        "multi_candidate_count": len(
            multi_candidates
        ),

        "single_candidate_recall": (
            single_candidate_recall
        ),

        "multi_candidate_recall": (
            multi_candidate_recall
        ),

        "single_reranking_seconds": (
            single_rerank_time
        ),

        "multi_reranking_seconds": (
            multi_rerank_time
        ),

        "single_query": single_result,

        "multi_query": multi_result,

        "single_reranked": single_reranked_result,

        "full_pipeline": full_result
    }


# ============================================================
# AGGREGATE METRICS
# ============================================================

def average(values):

    if not values:
        return None

    return float(np.mean(values))


def aggregate_metrics(details):

    if not details:
        return {}

    results = {}

    for name, key in CONFIGURATIONS.items():

        results[name] = {}

        for metric in METRIC_NAMES:

            values = [
                item[key]["metrics"][metric]
                for item in details
            ]

            results[name][metric] = average(values)

    return results


def print_metric_table(title, details):

    if not details:
        return

    results = aggregate_metrics(details)

    print("\n" + "=" * 90)

    print(f"{title} ({len(details)} questions)")

    print("=" * 90)

    print(
        f"\n{'Configuration':<28}"
        f"{'P@5':<12}"
        f"{'R@5':<12}"
        f"{'R@10':<12}"
        f"{'MRR@10':<12}"
    )

    print("-" * 76)

    for name, metrics in results.items():

        print(
            f"{name:<28}"
            f"{metrics['precision@5']:<12.4f}"
            f"{metrics['recall@5']:<12.4f}"
            f"{metrics['recall@10']:<12.4f}"
            f"{metrics['mrr@10']:<12.4f}"
        )

    print("=" * 90)


# ============================================================
# GROUP-WISE EVALUATION
# ============================================================

def build_question_groups(details):

    return {

        "overall": details,

        "original_questions": [

            item for item in details
            if item["question_group"] == "original"
        ],

        "additional_questions": [

            item for item in details
            if item["question_group"] == "additional"
        ],

        "single_chunk": [

            item for item in details
            if item["question_type"] == "single_chunk"
        ],

        "multi_chunk": [

            item for item in details
            if item["question_type"] == "multi_chunk"
        ]
    }


# ============================================================
# EXPANSION IMPACT ANALYSIS
# ============================================================

def analyze_expansion_impact(details):

    impact = {}

    for metric in METRIC_NAMES:

        improved = []
        degraded = []
        unchanged = []

        for item in details:

            without_expansion = (
                item["single_reranked"]["metrics"][metric]
            )

            with_expansion = (
                item["full_pipeline"]["metrics"][metric]
            )

            difference = (
                with_expansion - without_expansion
            )

            if difference > 1e-9:

                improved.append(item["id"])

            elif difference < -1e-9:

                degraded.append(item["id"])

            else:

                unchanged.append(item["id"])

        impact[metric] = {

            "improved": improved,

            "degraded": degraded,

            "unchanged": unchanged,

            "improved_count": len(improved),

            "degraded_count": len(degraded),

            "unchanged_count": len(unchanged)
        }

    return impact


# ============================================================
# CANDIDATE POOL ANALYSIS
# ============================================================

def analyze_candidate_pools(details):

    single_incomplete = [

        item["id"]
        for item in details
        if item["single_candidate_recall"] < 1.0
    ]

    multi_incomplete = [

        item["id"]
        for item in details
        if item["multi_candidate_recall"] < 1.0
    ]

    rescued_questions = [

        item["id"]
        for item in details

        if (
            item["multi_candidate_recall"]
            > item["single_candidate_recall"]
        )
    ]

    return {

        "average_single_pool_size": average([

            item["single_candidate_count"]
            for item in details
        ]),

        "average_multi_pool_size": average([

            item["multi_candidate_count"]
            for item in details
        ]),

        "single_candidate_recall": average([

            item["single_candidate_recall"]
            for item in details
        ]),

        "multi_candidate_recall": average([

            item["multi_candidate_recall"]
            for item in details
        ]),

        "single_incomplete_questions": single_incomplete,

        "multi_incomplete_questions": multi_incomplete,

        "questions_rescued_by_expansion": rescued_questions
    }


# ============================================================
# LATENCY ANALYSIS
# ============================================================

def analyze_latency(details):

    local_latencies = {}

    for name, key in CONFIGURATIONS.items():

        values = [

            item[key]["local_latency_seconds"]
            for item in details
        ]

        local_latencies[name] = {

            "mean_seconds": average(values),

            "median_seconds": float(
                np.median(values)
            ),

            "p95_seconds": float(
                np.percentile(values, 95)
            )
        }

    historical_expansion_time = None

    if PREVIOUS_RESULTS_PATH.exists():

        previous = load_json(PREVIOUS_RESULTS_PATH)

        previous_details = previous.get("details", [])

        previous_lookup = {
            item["id"]: item
            for item in previous_details
        }

        matching = (

            previous.get("document") == DOCUMENT_NAME

            and len(previous_details) == len(details)

            and all(

                item["id"] in previous_lookup

                and previous_lookup[item["id"]]["question"]
                == item["question"]

                and previous_lookup[item["id"]]
                .get("query_expansion", {})
                .get("queries")
                == item["expanded_queries"]

                for item in details
            )
        )

        if matching:

            historical_expansion_time = (
                previous
                .get("average_latencies", {})
                .get("query_generation_seconds")
            )

    estimated_full_latency = None

    estimated_savings = None

    estimated_reduction = None

    if historical_expansion_time is not None:

        estimated_full_latency = (

            historical_expansion_time

            + local_latencies[
                "Full pipeline"
            ]["mean_seconds"]
        )

        estimated_savings = (

            estimated_full_latency

            - local_latencies[
                "Single-query + reranker"
            ]["mean_seconds"]
        )

        if estimated_full_latency > 0:

            estimated_reduction = (

                estimated_savings
                / estimated_full_latency

            ) * 100

    return {

        "local_latencies": local_latencies,

        "historical_query_generation_seconds": (
            historical_expansion_time
        ),

        "estimated_uncached_full_pipeline_seconds": (
            estimated_full_latency
        ),

        "estimated_seconds_saved": estimated_savings,

        "estimated_latency_reduction_percent": (
            estimated_reduction
        )
    }


# ============================================================
# FAILURE ANALYSIS
# ============================================================

def analyze_failures(details):

    failures = {}

    for name, key in CONFIGURATIONS.items():

        complete_misses = []

        partial_retrieval = []

        complete_top10_misses = []

        for item in details:

            metrics = item[key]["metrics"]

            if metrics["recall@5"] == 0.0:

                complete_misses.append(item["id"])

            elif metrics["recall@5"] < 1.0:

                partial_retrieval.append(item["id"])

            if metrics["recall@10"] == 0.0:

                complete_top10_misses.append(item["id"])

        failures[name] = {

            "complete_top5_misses": complete_misses,

            "partial_top5_retrieval": partial_retrieval,

            "complete_top10_misses": complete_top10_misses
        }

    return failures


# ============================================================
# FINAL REPORT
# ============================================================

def generate_report(details):

    groups = build_question_groups(details)

    titles = {

        "overall": "OVERALL QUERY EXPANSION COMPARISON",

        "original_questions": "ORIGINAL QUESTIONS",

        "additional_questions": "ADDITIONAL QUESTIONS",

        "single_chunk": "SINGLE-CHUNK QUESTIONS",

        "multi_chunk": "MULTI-CHUNK QUESTIONS"
    }

    group_results = {}

    for name, group in groups.items():

        print_metric_table(
            titles[name],
            group
        )

        group_results[name] = {

            "question_count": len(group),

            "metrics": aggregate_metrics(group)
        }

    # --------------------------------------------------------
    # CANDIDATE POOLS
    # --------------------------------------------------------

    pools = analyze_candidate_pools(details)

    print("\n========== CANDIDATE POOL ANALYSIS ==========")

    print(
        "Average single-query pool:",
        round(pools["average_single_pool_size"], 2)
    )

    print(
        "Average multi-query pool:",
        round(pools["average_multi_pool_size"], 2)
    )

    print(
        f"Single-query candidate recall: "
        f"{pools['single_candidate_recall']:.4f}"
    )

    print(
        f"Multi-query candidate recall: "
        f"{pools['multi_candidate_recall']:.4f}"
    )

    print(
        "Incomplete single-query candidates:",
        pools["single_incomplete_questions"]
    )

    print(
        "Incomplete multi-query candidates:",
        pools["multi_incomplete_questions"]
    )

    print(
        "Questions rescued by expansion:",
        pools["questions_rescued_by_expansion"]
    )

    # --------------------------------------------------------
    # EXPANSION IMPACT
    # --------------------------------------------------------

    impact = analyze_expansion_impact(details)

    print("\n========== QUERY EXPANSION IMPACT ==========")

    print(
        "Comparison: Full pipeline vs "
        "Single-query + reranker"
    )

    for metric, result in impact.items():

        print(f"\nMetric: {metric}")

        print(
            "Improved:",
            result["improved_count"],
            result["improved"]
        )

        print(
            "Degraded:",
            result["degraded_count"],
            result["degraded"]
        )

        print(
            "Unchanged:",
            result["unchanged_count"]
        )

    # --------------------------------------------------------
    # LATENCY
    # --------------------------------------------------------

    latency = analyze_latency(details)

    print("\n========== LOCAL LATENCY ==========")

    print(
        f"\n{'Configuration':<28}"
        f"{'Mean (s)':<14}"
        f"{'Median (s)':<14}"
        f"{'P95 (s)':<14}"
    )

    print("-" * 70)

    for name, values in latency["local_latencies"].items():

        print(
            f"{name:<28}"
            f"{values['mean_seconds']:<14.4f}"
            f"{values['median_seconds']:<14.4f}"
            f"{values['p95_seconds']:<14.4f}"
        )

    if latency["estimated_seconds_saved"] is not None:

        print("\n========== ESTIMATED UNCACHED LATENCY ==========")

        print(
            f"Historical Gemini expansion time: "
            f"{latency['historical_query_generation_seconds']:.4f}s"
        )

        print(
            f"Estimated full pipeline latency: "
            f"{latency['estimated_uncached_full_pipeline_seconds']:.4f}s"
        )

        print(
            f"Estimated latency saved: "
            f"{latency['estimated_seconds_saved']:.4f}s"
        )

        print(
            f"Estimated latency reduction: "
            f"{latency['estimated_latency_reduction_percent']:.2f}%"
        )

    # --------------------------------------------------------
    # FAILURE ANALYSIS
    # --------------------------------------------------------

    failures = analyze_failures(details)

    print("\n========== FAILURE ANALYSIS ==========")

    for name, result in failures.items():

        print(f"\n{name}")

        print(
            "Complete top-5 misses:",
            result["complete_top5_misses"]
        )

        print(
            "Partial top-5 retrieval:",
            result["partial_top5_retrieval"]
        )

        print(
            "Complete top-10 misses:",
            result["complete_top10_misses"]
        )

    return {

        "configuration": {

            "document": DOCUMENT_NAME,

            "total_questions": len(details),

            "candidate_k_per_query": CANDIDATE_K,

            "final_k": FINAL_K,

            "metric_k": METRIC_K,

            "reranker": RERANKER_NAME,

            "query_expansion": "cached",

            "gemini_requests": 0
        },

        "aggregate_results": aggregate_metrics(details),

        "group_results": group_results,

        "candidate_pool_analysis": pools,

        "expansion_impact": impact,

        "latency_analysis": latency,

        "failure_analysis": failures,

        "details": details
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 90)
    print("DOCUMIND QUERY EXPANSION ABLATION STUDY")
    print("=" * 90)

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    dataset = load_dataset()

    questions = dataset["questions"]

    print("\nTotal questions:", len(questions))

    # --------------------------------------------------------
    # LOAD CACHE
    # --------------------------------------------------------

    cache = load_query_cache(questions)

    # --------------------------------------------------------
    # LOAD DOCUMENT
    # --------------------------------------------------------

    document = load_document()

    for item in questions:

        for index in item["relevant_chunks"]:

            if not 0 <= index < len(document["chunks"]):

                raise ValueError(
                    f"Invalid chunk {index} "
                    f"for {item['id']}."
                )

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    print("\nLoading models...")

    model = load_embedding_model()

    reranker = CrossEncoder(RERANKER_NAME)

    warmup_models(model, reranker)

    detailed_results = []

    # --------------------------------------------------------
    # QUESTION LOOP
    # --------------------------------------------------------

    for position, item in enumerate(
        questions,
        start=1
    ):

        print("\n" + "=" * 80)

        print(
            f"{position}/{len(questions)} | "
            f"{item['id']}: {item['question']}"
        )

        print("=" * 80)

        result = evaluate_question(
            item,
            document,
            model,
            reranker,
            cache,
            position
        )

        detailed_results.append(result)

    # --------------------------------------------------------
    # GENERATE AND SAVE REPORT
    # --------------------------------------------------------

    report = generate_report(detailed_results)

    save_json(OUTPUT_PATH, report)

    print("\n" + "=" * 90)
    print("ABLATION STUDY COMPLETED SUCCESSFULLY")
    print("=" * 90)

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()