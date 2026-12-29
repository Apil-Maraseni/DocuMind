import argparse
import hashlib
import json
import os
import pickle
import random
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

DATASET_PATH = (
    EVALUATION_DIR / "dataset_expanded.json"
)

CHUNKS_PATH = (
    EVALUATION_DIR / "sample_chunks.json"
)

DOCUMENTS_DIR = (
    BASE_DIR / "data" / "processed" / "documents"
)

OUTPUT_PATH = (
    EVALUATION_DIR / "single_query_depth_comparison.json"
)

CHECKPOINT_PATH = (
    EVALUATION_DIR / "single_query_depth_checkpoint.json"
)

PREVIOUS_RESULTS_PATH = (
    EVALUATION_DIR / "query_expansion_comparison.json"
)

DOCUMENT_NAME = "Sample.pdf"

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_DEPTHS = [10, 15, 20, 25, 30, 40, 50, 75]

BASELINE_DEPTH = 75

FINAL_K = 5
METRIC_K = 10

RANDOM_SEED = 42

METRIC_NAMES = [
    "precision@5",
    "recall@5",
    "recall@10",
    "mrr@10"
]


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="DocuMind single-query depth comparison"
    )

    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Restart evaluation without using the checkpoint."
    )

    return parser.parse_args()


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
        f"Cannot serialize object of type {type(value)}"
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
# FILE FINGERPRINT
# ============================================================

def file_fingerprint(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset():

    dataset = load_json(DATASET_PATH)

    if dataset["document"] != DOCUMENT_NAME:

        raise ValueError(
            "Unexpected document in evaluation dataset."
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

        if not item["question"].strip():

            raise ValueError(
                f"Empty question in {expected_id}."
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
                f"Duplicate chunk references in {expected_id}."
            )

    print("\n========== DATASET ==========")

    print("Document:", dataset["document"])
    print("Total questions:", len(questions))

    print(
        "Single-chunk questions:",
        sum(
            len(item["relevant_chunks"]) == 1
            for item in questions
        )
    )

    print(
        "Multi-chunk questions:",
        sum(
            len(item["relevant_chunks"]) > 1
            for item in questions
        )
    )

    print("=============================")

    return dataset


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

            if len(chunks) != len(document["embeddings"]):
                continue

            valid = all(

                chunk["text"] == exported["text"]

                and exported["chunk_index"] == index

                for index, (chunk, exported) in enumerate(
                    zip(chunks, exported_chunks)
                )
            )

            if not valid:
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

    if len(document["chunks"]) < max(CANDIDATE_DEPTHS):

        raise ValueError(
            "Document contains fewer chunks than the "
            "maximum candidate depth."
        )

    print("\n========== DOCUMENT ==========")

    print("Loaded:", document["filename"])
    print("Source file:", selected_path.name)
    print("Total chunks:", len(document["chunks"]))
    print("Chunk validation: PASSED")

    print("==============================")

    return document, selected_path


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================

def build_experiment_signature(document_path):

    return {

        "dataset_fingerprint": file_fingerprint(
            DATASET_PATH
        ),

        "document_fingerprint": file_fingerprint(
            document_path
        ),

        "script_fingerprint": file_fingerprint(
            Path(__file__)
        ),

        "retriever_fingerprint": file_fingerprint(
            BASE_DIR / "src" / "hybrid_retriever.py"
        ),

        "embedding_fingerprint": file_fingerprint(
            BASE_DIR / "src" / "embeddings.py"
        ),

        "reranker": RERANKER_NAME,

        "candidate_depths": CANDIDATE_DEPTHS,

        "baseline_depth": BASELINE_DEPTH,

        "final_k": FINAL_K,

        "metric_k": METRIC_K,

        "random_seed": RANDOM_SEED
    }


def load_checkpoint(signature, questions, fresh=False):

    if fresh or not CHECKPOINT_PATH.exists():
        return []

    checkpoint = load_json(CHECKPOINT_PATH)

    if checkpoint.get("signature") != signature:

        raise ValueError(
            "Evaluation configuration or source files have "
            "changed. Run with --fresh to restart."
        )

    details = checkpoint["details"]

    if len(details) > len(questions):

        raise ValueError(
            "Checkpoint contains too many questions."
        )

    expected_ids = [
        item["id"]
        for item in questions[:len(details)]
    ]

    completed_ids = [
        item["id"]
        for item in details
    ]

    if completed_ids != expected_ids:

        raise ValueError(
            "Checkpoint question sequence is invalid. "
            "Run with --fresh."
        )

    expected_depths = {
        str(depth) for depth in CANDIDATE_DEPTHS
    }

    for item in details:

        if set(item["depths"]) != expected_depths:

            raise ValueError(
                "Incomplete checkpoint data. Run with --fresh."
            )

    print("\nCheckpoint found.")
    print("Completed questions:", len(details))

    return details


def save_checkpoint(signature, details):

    save_json(
        CHECKPOINT_PATH,
        {
            "signature": signature,
            "completed_questions": len(details),
            "details": details
        }
    )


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


def get_relevant_ranks(ranking, relevant):

    return {

        str(candidate["chunk_index"]): rank

        for rank, candidate in enumerate(
            ranking,
            start=1
        )

        if candidate["chunk_index"] in relevant
    }


# ============================================================
# SINGLE-QUERY HYBRID RETRIEVAL
# ============================================================

def retrieve_candidates(
    question,
    document,
    model,
    depth
):

    start = time.perf_counter()

    results = hybrid_retrieve(
        query=question,
        chunks=document["chunks"],
        embeddings=document["embeddings"],
        model=model,
        top_k=depth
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

    if len(candidates) != depth:

        raise ValueError(
            f"Expected {depth} candidates, "
            f"received {len(candidates)}."
        )

    indices = {
        candidate["chunk_index"]
        for candidate in candidates
    }

    if len(indices) != len(candidates):

        raise ValueError(
            "Duplicate chunks returned by hybrid retrieval."
        )

    return candidates, elapsed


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

    if len(scores) != len(candidates):

        raise ValueError(
            "Reranker score count does not match "
            "candidate count."
        )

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
# MODEL WARM-UP
# ============================================================

def warmup_models(
    model,
    reranker,
    document,
    question
):

    print("\n========== MODEL WARM-UP ==========")

    model.encode(
        ["This is a warm-up query."],
        convert_to_numpy=True
    )

    for depth in [
        min(CANDIDATE_DEPTHS),
        max(CANDIDATE_DEPTHS)
    ]:

        candidates, _ = retrieve_candidates(
            question,
            document,
            model,
            depth
        )

        rerank_candidates(
            question,
            candidates,
            reranker
        )

    print("Warm-up completed.")


# ============================================================
# EVALUATE ONE CANDIDATE DEPTH
# ============================================================

def evaluate_depth(
    question,
    relevant,
    document,
    model,
    reranker,
    depth
):

    # --------------------------------------------------------
    # 1. HYBRID RETRIEVAL
    # --------------------------------------------------------

    candidates, retrieval_time = retrieve_candidates(
        question,
        document,
        model,
        depth
    )

    candidate_recall = calculate_candidate_recall(
        candidates,
        relevant
    )

    candidate_indices = [
        candidate["chunk_index"]
        for candidate in candidates
    ]

    candidate_ranks = get_relevant_ranks(
        candidates,
        relevant
    )

    # --------------------------------------------------------
    # 2. CROSS-ENCODER RERANKING
    # --------------------------------------------------------

    reranked, reranking_time = rerank_candidates(
        question,
        candidates,
        reranker
    )

    reranked_indices = [
        candidate["chunk_index"]
        for candidate in reranked
    ]

    reranked_ranks = get_relevant_ranks(
        reranked,
        relevant
    )

    # --------------------------------------------------------
    # 3. METRICS
    # --------------------------------------------------------

    metrics = calculate_metrics(
        reranked_indices,
        relevant
    )

    total_time = retrieval_time + reranking_time

    # --------------------------------------------------------
    # 4. MISSING RELEVANT CHUNKS
    # --------------------------------------------------------

    missing_candidates = sorted(
        relevant.difference(
            set(candidate_indices)
        )
    )

    missing_top5 = sorted(
        relevant.difference(
            set(reranked_indices[:FINAL_K])
        )
    )

    # --------------------------------------------------------
    # 5. RETURN RESULTS
    # --------------------------------------------------------

    return {

        "depth": depth,

        "candidate_count": len(candidates),

        "candidate_recall": candidate_recall,

        "candidate_indices": candidate_indices,

        "candidate_relevant_ranks": candidate_ranks,

        "reranked_relevant_ranks": reranked_ranks,

        "retrieved_chunks": reranked_indices[:METRIC_K],

        "production_top_5": reranked_indices[:FINAL_K],

        "missing_candidates": missing_candidates,

        "missing_top5": missing_top5,

        "metrics": metrics,

        "retrieval_seconds": retrieval_time,

        "reranking_seconds": reranking_time,

        "total_seconds": total_time
    }


# ============================================================
# EVALUATE ONE QUESTION
# ============================================================

def evaluate_question(
    item,
    document,
    model,
    reranker,
    position
):

    question_id = item["id"]

    question = item["question"]

    relevant = set(item["relevant_chunks"])

    depth_results = {}

    # Randomize execution order for each question
    # to reduce systematic timing bias.

    execution_order = CANDIDATE_DEPTHS.copy()

    rng = random.Random(
        RANDOM_SEED + position
    )

    rng.shuffle(execution_order)

    for depth in execution_order:

        result = evaluate_depth(
            question,
            relevant,
            document,
            model,
            reranker,
            depth
        )

        depth_results[str(depth)] = result

    # Store results in ascending depth order.

    depth_results = {

        str(depth): depth_results[str(depth)]

        for depth in CANDIDATE_DEPTHS
    }

    # --------------------------------------------------------
    # DISPLAY QUESTION RESULTS
    # --------------------------------------------------------

    print("Relevant chunks:", sorted(relevant))

    print(
        f"\n{'Depth':<9}"
        f"{'Cand.R':<11}"
        f"{'R@5':<10}"
        f"{'MRR@10':<11}"
        f"{'Time(s)':<11}"
        f"Relevant ranks"
    )

    print("-" * 80)

    for depth in CANDIDATE_DEPTHS:

        result = depth_results[str(depth)]

        metrics = result["metrics"]

        print(
            f"{depth:<9}"
            f"{result['candidate_recall']:<11.4f}"
            f"{metrics['recall@5']:<10.4f}"
            f"{metrics['mrr@10']:<11.4f}"
            f"{result['total_seconds']:<11.4f}"
            f"{result['reranked_relevant_ranks']}"
        )

    return {

        "id": question_id,

        "question": question,

        "relevant_chunks": sorted(relevant),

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

        "execution_order": execution_order,

        "depths": depth_results
    }


# ============================================================
# STATISTICAL UTILITIES
# ============================================================

def average(values):

    if not values:
        return None

    return float(np.mean(values))


def latency_statistics(values):

    return {

        "mean": float(np.mean(values)),

        "median": float(np.median(values)),

        "p95": float(np.percentile(values, 95)),

        "minimum": float(np.min(values)),

        "maximum": float(np.max(values))
    }


# ============================================================
# AGGREGATE RESULTS
# ============================================================

def aggregate_results(details):

    if not details:
        return {}

    aggregate = {}

    for depth in CANDIDATE_DEPTHS:

        key = str(depth)

        results = [
            item["depths"][key]
            for item in details
        ]

        metrics = {}

        for metric in METRIC_NAMES:

            metrics[metric] = average([

                result["metrics"][metric]
                for result in results
            ])

        aggregate[key] = {

            "candidate_recall": average([

                result["candidate_recall"]
                for result in results
            ]),

            "metrics": metrics,

            "retrieval_latency": latency_statistics([

                result["retrieval_seconds"]
                for result in results
            ]),

            "reranking_latency": latency_statistics([

                result["reranking_seconds"]
                for result in results
            ]),

            "total_latency": latency_statistics([

                result["total_seconds"]
                for result in results
            ])
        }

    return aggregate


# ============================================================
# QUESTION GROUPS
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
# PRINT METRIC TABLE
# ============================================================

def print_metric_table(title, details, aggregate):

    print("\n" + "=" * 105)

    print(f"{title} ({len(details)} questions)")

    print("=" * 105)

    print(
        f"\n{'Depth':<10}"
        f"{'Cand.R':<12}"
        f"{'P@5':<12}"
        f"{'R@5':<12}"
        f"{'R@10':<12}"
        f"{'MRR@10':<12}"
        f"{'Mean(s)':<12}"
        f"{'P95(s)':<12}"
    )

    print("-" * 94)

    for depth in CANDIDATE_DEPTHS:

        result = aggregate[str(depth)]

        metrics = result["metrics"]

        print(
            f"{depth:<10}"
            f"{result['candidate_recall']:<12.4f}"
            f"{metrics['precision@5']:<12.4f}"
            f"{metrics['recall@5']:<12.4f}"
            f"{metrics['recall@10']:<12.4f}"
            f"{metrics['mrr@10']:<12.4f}"
            f"{result['total_latency']['mean']:<12.4f}"
            f"{result['total_latency']['p95']:<12.4f}"
        )

    print("=" * 105)


# ============================================================
# LATENCY COMPARISON
# ============================================================

def analyze_latency(aggregate):

    baseline_latency = aggregate[
        str(BASELINE_DEPTH)
    ]["total_latency"]["mean"]

    comparison = {}

    for depth in CANDIDATE_DEPTHS:

        key = str(depth)

        result = aggregate[key]

        current_latency = (
            result["total_latency"]["mean"]
        )

        reduction = (
            (baseline_latency - current_latency)
            / baseline_latency
        ) * 100

        speedup = (
            baseline_latency / current_latency
        )

        comparison[key] = {

            "retrieval_mean_seconds": (
                result["retrieval_latency"]["mean"]
            ),

            "reranking_mean_seconds": (
                result["reranking_latency"]["mean"]
            ),

            "total_mean_seconds": current_latency,

            "total_median_seconds": (
                result["total_latency"]["median"]
            ),

            "total_p95_seconds": (
                result["total_latency"]["p95"]
            ),

            "latency_reduction_percent": reduction,

            "speedup": speedup
        }

    return comparison


def print_latency_table(comparison):

    print("\n" + "=" * 110)

    print("LATENCY COMPARISON AGAINST DEPTH 75")

    print("=" * 110)

    print(
        f"\n{'Depth':<9}"
        f"{'Retrieve(s)':<14}"
        f"{'Rerank(s)':<14}"
        f"{'Mean(s)':<12}"
        f"{'Median(s)':<12}"
        f"{'P95(s)':<12}"
        f"{'Reduction':<14}"
        f"{'Speedup':<12}"
    )

    print("-" * 99)

    for depth in CANDIDATE_DEPTHS:

        result = comparison[str(depth)]

        reduction = (
            f"{result['latency_reduction_percent']:.2f}%"
        )

        speedup = f"{result['speedup']:.2f}x"

        print(
            f"{depth:<9}"
            f"{result['retrieval_mean_seconds']:<14.4f}"
            f"{result['reranking_mean_seconds']:<14.4f}"
            f"{result['total_mean_seconds']:<12.4f}"
            f"{result['total_median_seconds']:<12.4f}"
            f"{result['total_p95_seconds']:<12.4f}"
            f"{reduction:<14}"
            f"{speedup:<12}"
        )

    print("=" * 110)


# ============================================================
# INDIVIDUAL QUESTION IMPACT
# ============================================================

def analyze_question_impact(details):

    comparisons = {}

    baseline_key = str(BASELINE_DEPTH)

    for depth in CANDIDATE_DEPTHS:

        key = str(depth)

        comparisons[key] = {}

        for metric in METRIC_NAMES:

            improved = []
            degraded = []
            unchanged = []

            for item in details:

                baseline = (
                    item["depths"][baseline_key]
                    ["metrics"][metric]
                )

                current = (
                    item["depths"][key]
                    ["metrics"][metric]
                )

                difference = current - baseline

                if difference > 1e-9:

                    improved.append(item["id"])

                elif difference < -1e-9:

                    degraded.append(item["id"])

                else:

                    unchanged.append(item["id"])

            comparisons[key][metric] = {

                "improved": improved,

                "degraded": degraded,

                "unchanged": unchanged,

                "improved_count": len(improved),

                "degraded_count": len(degraded),

                "unchanged_count": len(unchanged)
            }

    return comparisons


def print_question_impact(comparisons):

    print("\n" + "=" * 90)

    print("QUESTION-LEVEL IMPACT COMPARED WITH DEPTH 75")

    print("=" * 90)

    for depth in CANDIDATE_DEPTHS:

        if depth == BASELINE_DEPTH:
            continue

        print(f"\nDepth: {depth}")

        for metric in METRIC_NAMES:

            result = comparisons[str(depth)][metric]

            print(
                f"{metric:<15}"
                f"Improved: {result['improved_count']:<5}"
                f"Degraded: {result['degraded_count']:<5}"
                f"Unchanged: {result['unchanged_count']}"
            )

            if result["degraded"]:

                print(
                    "  Degraded questions:",
                    result["degraded"]
                )

            if result["improved"]:

                print(
                    "  Improved questions:",
                    result["improved"]
                )


# ============================================================
# FAILURE ANALYSIS
# ============================================================

def analyze_failures(details):

    failures = {}

    for depth in CANDIDATE_DEPTHS:

        key = str(depth)

        incomplete_candidates = []

        complete_top5_misses = []

        partial_top5_retrieval = []

        complete_top10_misses = []

        for item in details:

            result = item["depths"][key]

            metrics = result["metrics"]

            if result["candidate_recall"] < 1.0:

                incomplete_candidates.append(
                    item["id"]
                )

            if metrics["recall@5"] == 0.0:

                complete_top5_misses.append(
                    item["id"]
                )

            elif metrics["recall@5"] < 1.0:

                partial_top5_retrieval.append(
                    item["id"]
                )

            if metrics["recall@10"] == 0.0:

                complete_top10_misses.append(
                    item["id"]
                )

        failures[key] = {

            "incomplete_candidate_recall": (
                incomplete_candidates
            ),

            "complete_top5_misses": (
                complete_top5_misses
            ),

            "partial_top5_retrieval": (
                partial_top5_retrieval
            ),

            "complete_top10_misses": (
                complete_top10_misses
            )
        }

    return failures


def print_failures(failures):

    print("\n" + "=" * 90)

    print("FAILURE ANALYSIS")

    print("=" * 90)

    for depth in CANDIDATE_DEPTHS:

        result = failures[str(depth)]

        print(f"\nDepth: {depth}")

        print(
            "Incomplete candidate recall:",
            result["incomplete_candidate_recall"]
        )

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


# ============================================================
# BASELINE CONSISTENCY CHECK
# ============================================================

def verify_previous_baseline(details, aggregate):

    if not PREVIOUS_RESULTS_PATH.exists():

        return {
            "status": "previous_results_not_found"
        }

    previous = load_json(PREVIOUS_RESULTS_PATH)

    previous_details = previous.get("details", [])

    previous_lookup = {
        item["id"]: item
        for item in previous_details
    }

    if (
        len(previous_details) != len(details)
        or len(previous_lookup) != len(details)
    ):

        return {
            "status": "question_count_mismatch"
        }

    for item in details:

        old = previous_lookup.get(item["id"])

        if (
            old is None
            or old["question"] != item["question"]
            or sorted(old["relevant_chunks"])
            != item["relevant_chunks"]
        ):

            return {
                "status": "dataset_mismatch"
            }

    previous_metrics = previous[
        "aggregate_results"
    ]["Single-query + reranker"]

    current_metrics = aggregate[
        str(BASELINE_DEPTH)
    ]["metrics"]

    differences = {}

    for metric in METRIC_NAMES:

        differences[metric] = (
            current_metrics[metric]
            - previous_metrics[metric]
        )

    changed_questions = []

    for item in details:

        old_metrics = previous_lookup[
            item["id"]
        ]["single_reranked"]["metrics"]

        new_metrics = item["depths"][
            str(BASELINE_DEPTH)
        ]["metrics"]

        if any(

            abs(new_metrics[metric] - old_metrics[metric])
            > 1e-9

            for metric in METRIC_NAMES
        ):

            changed_questions.append(item["id"])

    matches = (
        not changed_questions

        and all(
            abs(value) <= 1e-9
            for value in differences.values()
        )
    )

    return {

        "status": (
            "matched" if matches else "different"
        ),

        "metric_differences": differences,

        "changed_questions": changed_questions
    }


# ============================================================
# DEPTH SELECTION ANALYSIS
# ============================================================

def analyze_depth_selection(
    details,
    aggregate,
    impact
):

    baseline = aggregate[
        str(BASELINE_DEPTH)
    ]

    matching_aggregate = []

    no_question_regressions = []

    full_candidate_recall = []

    strict_candidates = []

    for depth in CANDIDATE_DEPTHS:

        key = str(depth)

        result = aggregate[key]

        matches_or_improves = all(

            result["metrics"][metric]
            >= baseline["metrics"][metric] - 1e-9

            for metric in METRIC_NAMES
        )

        no_regressions = all(

            impact[key][metric]["degraded_count"] == 0

            for metric in METRIC_NAMES
        )

        complete_candidates = all(

            abs(
                item["depths"][key]["candidate_recall"]
                - 1.0
            ) <= 1e-9

            for item in details
        )

        if matches_or_improves:

            matching_aggregate.append(depth)

        if no_regressions:

            no_question_regressions.append(depth)

        if complete_candidates:

            full_candidate_recall.append(depth)

        if (
            matches_or_improves
            and no_regressions
            and complete_candidates
        ):

            strict_candidates.append(depth)

    fastest_strict = None

    if strict_candidates:

        fastest_strict = min(
            strict_candidates,
            key=lambda depth: (
                aggregate[str(depth)]
                ["total_latency"]["mean"]
            )
        )

    return {

        "matching_or_better_aggregate_metrics": (
            matching_aggregate
        ),

        "depths_without_question_regressions": (
            no_question_regressions
        ),

        "depths_with_full_candidate_recall": (
            full_candidate_recall
        ),

        "strict_candidate_depths": strict_candidates,

        "smallest_strict_depth": (
            min(strict_candidates)
            if strict_candidates else None
        ),

        "fastest_measured_strict_depth": fastest_strict
    }


def print_depth_selection(selection):

    print("\n" + "=" * 90)

    print("CANDIDATE DEPTH SELECTION SUMMARY")

    print("=" * 90)

    print(
        "Matching or better aggregate metrics:",
        selection["matching_or_better_aggregate_metrics"]
    )

    print(
        "No individual metric regressions:",
        selection["depths_without_question_regressions"]
    )

    print(
        "Full candidate recall:",
        selection["depths_with_full_candidate_recall"]
    )

    print(
        "Depths satisfying all strict criteria:",
        selection["strict_candidate_depths"]
    )

    print(
        "Smallest strict depth:",
        selection["smallest_strict_depth"]
    )

    print(
        "Fastest measured strict depth:",
        selection["fastest_measured_strict_depth"]
    )


# ============================================================
# FINAL REPORT
# ============================================================

def generate_report(details, signature):

    groups = build_question_groups(details)

    titles = {

        "overall": "OVERALL SINGLE-QUERY DEPTH COMPARISON",

        "original_questions": "ORIGINAL QUESTIONS",

        "additional_questions": "ADDITIONAL QUESTIONS",

        "single_chunk": "SINGLE-CHUNK QUESTIONS",

        "multi_chunk": "MULTI-CHUNK QUESTIONS"
    }

    group_results = {}

    for group_name, group_details in groups.items():

        if not group_details:
            continue

        aggregate = aggregate_results(group_details)

        print_metric_table(
            titles[group_name],
            group_details,
            aggregate
        )

        group_results[group_name] = {

            "question_count": len(group_details),

            "results": aggregate
        }

    overall = group_results["overall"]["results"]

    # --------------------------------------------------------
    # LATENCY ANALYSIS
    # --------------------------------------------------------

    latency = analyze_latency(overall)

    print_latency_table(latency)

    # --------------------------------------------------------
    # QUESTION-LEVEL IMPACT
    # --------------------------------------------------------

    impact = analyze_question_impact(details)

    print_question_impact(impact)

    # --------------------------------------------------------
    # FAILURE ANALYSIS
    # --------------------------------------------------------

    failures = analyze_failures(details)

    print_failures(failures)

    # --------------------------------------------------------
    # BASELINE VERIFICATION
    # --------------------------------------------------------

    baseline_check = verify_previous_baseline(
        details,
        overall
    )

    print("\n========== BASELINE VERIFICATION ==========")

    print("Status:", baseline_check["status"])

    if "changed_questions" in baseline_check:

        print(
            "Changed questions:",
            baseline_check["changed_questions"]
        )

        print(
            "Metric differences:",
            baseline_check["metric_differences"]
        )

    # --------------------------------------------------------
    # DEPTH SELECTION
    # --------------------------------------------------------

    selection = analyze_depth_selection(
        details,
        overall,
        impact
    )

    print_depth_selection(selection)

    return {

        "configuration": {

            "document": DOCUMENT_NAME,

            "total_questions": len(details),

            "candidate_depths": CANDIDATE_DEPTHS,

            "baseline_depth": BASELINE_DEPTH,

            "reranker": RERANKER_NAME,

            "final_k": FINAL_K,

            "metric_k": METRIC_K,

            "query_expansion": False,

            "gemini_requests": 0,

            "random_seed": RANDOM_SEED
        },

        "experiment_signature": signature,

        "aggregate_results": overall,

        "group_results": group_results,

        "latency_comparison": latency,

        "question_impact": impact,

        "failure_analysis": failures,

        "baseline_verification": baseline_check,

        "depth_selection": selection,

        "details": details
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    args = parse_arguments()

    print("\n" + "=" * 90)

    print("DOCUMIND SINGLE-QUERY CANDIDATE DEPTH EXPERIMENT")

    print("=" * 90)

    print("Candidate depths:", CANDIDATE_DEPTHS)
    print("Baseline depth:", BASELINE_DEPTH)
    print("Reranker:", RERANKER_NAME)
    print("Query expansion: Disabled")
    print("Gemini API requests: 0")

    # --------------------------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------------------------

    dataset = load_dataset()

    questions = dataset["questions"]

    # --------------------------------------------------------
    # 2. LOAD DOCUMENT
    # --------------------------------------------------------

    document, document_path = load_document()

    for item in questions:

        for index in item["relevant_chunks"]:

            if not 0 <= index < len(document["chunks"]):

                raise ValueError(
                    f"Invalid chunk {index} in {item['id']}."
                )

    # --------------------------------------------------------
    # 3. LOAD CHECKPOINT
    # --------------------------------------------------------

    signature = build_experiment_signature(
        document_path
    )

    detailed_results = load_checkpoint(
        signature,
        questions,
        fresh=args.fresh
    )

    completed_count = len(detailed_results)

    print(
        "\nRemaining questions:",
        len(questions) - completed_count
    )

    # --------------------------------------------------------
    # 4. LOAD MODELS
    # --------------------------------------------------------

    if completed_count < len(questions):

        print("\nLoading models...")

        model = load_embedding_model()

        reranker = CrossEncoder(RERANKER_NAME)

        print("Models loaded successfully.")

        warmup_models(
            model,
            reranker,
            document,
            questions[0]["question"]
        )

    # --------------------------------------------------------
    # 5. EVALUATION LOOP
    # --------------------------------------------------------

    experiment_start = time.perf_counter()

    try:

        for position, item in enumerate(
            questions,
            start=1
        ):

            if position <= completed_count:
                continue

            print("\n" + "=" * 90)

            print(
                f"{position}/{len(questions)} | "
                f"{item['id']}: {item['question']}"
            )

            print("=" * 90)

            result = evaluate_question(
                item,
                document,
                model,
                reranker,
                position
            )

            detailed_results.append(result)

            save_checkpoint(
                signature,
                detailed_results
            )

            # Estimate remaining time for this run.

            elapsed = (
                time.perf_counter() - experiment_start
            )

            processed = (
                len(detailed_results) - completed_count
            )

            remaining = (
                len(questions) - len(detailed_results)
            )

            estimated_remaining = (
                elapsed / processed
            ) * remaining

            print(
                f"\nProgress saved: "
                f"{len(detailed_results)}/{len(questions)}"
            )

            print(
                f"Estimated remaining time: "
                f"{estimated_remaining / 60:.2f} minutes"
            )

    except KeyboardInterrupt:

        print("\nEvaluation interrupted.")

        print(
            "Completed questions have been checkpointed."
        )

        print("Run the same command again to resume.")

        return

    # --------------------------------------------------------
    # 6. GENERATE FINAL REPORT
    # --------------------------------------------------------

    report = generate_report(
        detailed_results,
        signature
    )

    # --------------------------------------------------------
    # 7. SAVE FINAL RESULTS
    # --------------------------------------------------------

    save_json(
        OUTPUT_PATH,
        report
    )

    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    print("\n" + "=" * 90)

    print("CANDIDATE DEPTH EXPERIMENT COMPLETED SUCCESSFULLY")

    print("=" * 90)

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()