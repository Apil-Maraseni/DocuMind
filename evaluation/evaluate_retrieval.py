import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

from src.embeddings import load_embedding_model
from src.hybrid_retriever import hybrid_retrieve
from src.query_expansion import expand_query


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "evaluation"

DOCUMENTS_DIR = (
    BASE_DIR / "data" / "processed" / "documents"
)

DATASET_PATHS = {
    "original": EVALUATION_DIR / "dataset.json",
    "expanded": EVALUATION_DIR / "dataset_expanded.json"
}

CACHE_PATH = EVALUATION_DIR / "query_expansion_cache.json"

DOCUMENT_NAME = "Sample.pdf"

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_K = 75
METRIC_K = 10
FINAL_K = 5

RERANK_DEPTHS = [30, 50, 75, "all"]

REQUEST_INTERVAL = 4.5

EVALUATION_VERSION = 2

METRIC_NAMES = [
    "precision@5",
    "recall@5",
    "recall@10",
    "mrr@10"
]

CONFIGURATIONS = {
    "Single-query hybrid": "single_query",
    "Multi-query RRF": "multi_query",
    "Full pipeline": "full_pipeline"
}

last_request_time = 0.0


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="DocuMind retrieval evaluation"
    )

    parser.add_argument(
        "--dataset",
        choices=["original", "expanded"],
        default="original",
        help="Choose the evaluation dataset."
    )

    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore an existing evaluation checkpoint."
    )

    parser.add_argument(
        "--refresh-queries",
        action="store_true",
        help="Regenerate expanded queries and restart evaluation."
    )

    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Enable detailed Q15 diagnostics."
    )

    return parser.parse_args()


# ============================================================
# JSON UTILITIES
# ============================================================

def load_json(path):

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

    with open(temporary_path, "w", encoding="utf-8") as file:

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
# DATASET LOADING
# ============================================================

def load_dataset(dataset_name):

    path = DATASET_PATHS[dataset_name]

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    dataset = load_json(path)

    if dataset["document"] != DOCUMENT_NAME:
        raise ValueError(
            "Dataset document does not match configuration."
        )

    questions = dataset["questions"]

    expected_count = (
        25 if dataset_name == "original" else 75
    )

    if len(questions) != expected_count:
        raise ValueError(
            f"Expected {expected_count} questions, "
            f"found {len(questions)}."
        )

    for position, item in enumerate(questions, start=1):

        expected_id = f"Q{position:02d}"

        if item["id"] != expected_id:
            raise ValueError(
                f"Expected {expected_id}, found {item['id']}."
            )

        relevant = item["relevant_chunks"]

        if not relevant or any(
            type(index) is not int for index in relevant
        ):
            raise ValueError(
                f"Invalid relevant chunks for {expected_id}."
            )

        if len(relevant) != len(set(relevant)):
            raise ValueError(
                f"Duplicate chunk labels for {expected_id}."
            )

    if dataset_name == "expanded":

        original = load_json(DATASET_PATHS["original"])

        if questions[:25] != original["questions"]:
            raise ValueError(
                "The original 25 questions have changed "
                "inside the expanded dataset."
            )

    print("\n========== DATASET ==========")
    print("Dataset:", dataset_name)
    print("Document:", dataset["document"])
    print("Total questions:", len(questions))
    print("=============================")

    return dataset


# ============================================================
# DOCUMENT LOADING
# ============================================================

def load_document():

    matching_documents = []

    for file_path in sorted(DOCUMENTS_DIR.glob("*.pkl")):

        try:

            with open(file_path, "rb") as file:
                document = pickle.load(file)

            if (
                isinstance(document, dict)
                and document.get("filename") == DOCUMENT_NAME
            ):

                matching_documents.append(
                    (file_path, document)
                )

        except Exception as error:

            print(
                f"Skipping {file_path.name}: {error}"
            )

    if not matching_documents:
        raise FileNotFoundError(
            f"{DOCUMENT_NAME} not found in {DOCUMENTS_DIR}"
        )

    selected_path, document = max(
        matching_documents,
        key=lambda item: len(item[1].get("chunks", []))
    )

    if len(document["chunks"]) != len(document["embeddings"]):
        raise ValueError(
            "Chunk count and embedding count do not match."
        )

    print("\n========== DOCUMENT ==========")
    print("Loaded:", document["filename"])
    print("Source file:", selected_path.name)
    print("Total chunks:", len(document["chunks"]))
    print("==============================")

    return document, selected_path


# ============================================================
# DOCUMENT VALIDATION
# ============================================================

def validate_document(document, questions):

    chunks = document["chunks"]

    exported_path = (
        EVALUATION_DIR / "sample_chunks.json"
    )

    if not exported_path.exists():
        raise FileNotFoundError(
            "sample_chunks.json is required to verify "
            "the evaluation document."
        )

    exported_chunks = load_json(exported_path)

    if len(chunks) != len(exported_chunks):
        raise ValueError(
            "Document chunk count differs from sample_chunks.json."
        )

    for index, (chunk, exported) in enumerate(
        zip(chunks, exported_chunks)
    ):

        if (
            exported["chunk_index"] != index
            or chunk["text"] != exported["text"]
        ):

            raise ValueError(
                f"Chunk mismatch detected at index {index}."
            )

    for item in questions:

        for index in item["relevant_chunks"]:

            if not 0 <= index < len(chunks):

                raise ValueError(
                    f"Invalid chunk {index} in {item['id']}."
                )

    print("Document and chunk validation: PASSED")


# ============================================================
# QUERY EXPANSION CACHE
# ============================================================

def load_query_cache():

    if CACHE_PATH.exists():

        cache = load_json(CACHE_PATH)

        print(
            "\nCached query expansions:",
            len(cache)
        )

        return cache

    return {}


def wait_for_request():

    global last_request_time

    elapsed = time.monotonic() - last_request_time

    remaining = REQUEST_INTERVAL - elapsed

    if remaining > 0:
        time.sleep(remaining)

    last_request_time = time.monotonic()


def get_expanded_queries(
    question,
    cache,
    refresh=False
):

    if not refresh and question in cache:

        queries = cache[question]

        if (
            isinstance(queries, list)
            and len(queries) == 4
            and queries[0] == question
        ):

            return queries, True, None

    print("Generating query expansions...")

    wait_for_request()

    start = time.perf_counter()

    generated_queries = expand_query(question)

    generation_time = time.perf_counter() - start

    if not isinstance(generated_queries, (list, tuple)):

        raise RuntimeError(
            "Query expansion returned an invalid response."
        )

    unique_queries = []
    seen = set()

    for query in [question] + list(generated_queries):

        if not isinstance(query, str):
            continue

        cleaned = query.strip()

        normalized = cleaned.casefold()

        if cleaned and normalized not in seen:

            unique_queries.append(cleaned)
            seen.add(normalized)

    if len(unique_queries) != 4:

        raise RuntimeError(
            "Expected the original question and three unique "
            "expanded queries. Evaluation stopped to avoid "
            "saving an inconsistent experiment. "
            "Run the command again to resume."
        )

    cache[question] = unique_queries

    save_json(CACHE_PATH, cache)

    return unique_queries, False, generation_time


# ============================================================
# CHECKPOINT MANAGEMENT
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


def build_experiment_signature(
    dataset_name,
    document_path,
    diagnostics
):

    return {
        "version": EVALUATION_VERSION,
        "dataset": dataset_name,
        "dataset_fingerprint": file_fingerprint(
            DATASET_PATHS[dataset_name]
        ),
        "document_fingerprint": file_fingerprint(
            document_path
        ),
        "reranker": RERANKER_NAME,
        "candidate_k": CANDIDATE_K,
        "metric_k": METRIC_K,
        "final_k": FINAL_K,
        "diagnostics": diagnostics,
        "script_fingerprint": file_fingerprint(
            Path(__file__)
        ),
        "retriever_fingerprint": file_fingerprint(
            BASE_DIR / "src" / "hybrid_retriever.py"
        ),
        "expansion_fingerprint": file_fingerprint(
            BASE_DIR / "src" / "query_expansion.py"
        ),
        "embedding_fingerprint": file_fingerprint(
            BASE_DIR / "src" / "embeddings.py"
        )
    }


def load_checkpoint(path, signature, fresh=False):

    if fresh or not path.exists():
        return []

    checkpoint = load_json(path)

    if checkpoint.get("signature") != signature:

        raise ValueError(
            "The dataset, document, code or evaluation "
            "configuration has changed. Use --fresh "
            "to start a new evaluation."
        )

    completed = checkpoint["details"]

    print("\nCheckpoint found.")
    print("Completed questions:", len(completed))

    return completed


def save_checkpoint(path, signature, details):

    checkpoint = {
        "signature": signature,
        "completed_questions": len(details),
        "details": details
    }

    save_json(path, checkpoint)


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def precision_at_k(retrieved, relevant, k):

    if not retrieved:
        return 0.0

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


def reciprocal_rank(retrieved, relevant, k=METRIC_K):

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


# ============================================================
# SINGLE-QUERY HYBRID RETRIEVAL
# ============================================================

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
        int(result["chunk_index"])
        for result in results
    ]

    return retrieved, elapsed


# ============================================================
# MULTI-QUERY RRF RETRIEVAL
# ============================================================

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

            chunk_index = int(result["chunk_index"])

            if chunk_index not in candidates:

                candidates[chunk_index] = {
                    "chunk_index": chunk_index,
                    "text": result["text"],
                    "rrf_score": 0.0,
                    "retrieval_evidence": []
                }

            candidates[chunk_index]["rrf_score"] += (
                float(result["rrf_score"])
            )

            candidates[chunk_index][
                "retrieval_evidence"
            ].append({

                "query": expanded_query,

                "rrf_score": float(
                    result["rrf_score"]
                ),

                "cosine_similarity": float(
                    result["cosine_similarity"]
                )
            })

    ranked_candidates = sorted(
        candidates.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    for rank, candidate in enumerate(
        ranked_candidates,
        start=1
    ):

        candidate["rrf_rank"] = rank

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

    ranked_candidates = []

    for candidate, score in zip(candidates, scores):

        updated = candidate.copy()

        updated["rerank_score"] = float(score)

        ranked_candidates.append(updated)

    ranked_candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    for rank, candidate in enumerate(
        ranked_candidates,
        start=1
    ):

        candidate["rerank_rank"] = rank

    elapsed = time.perf_counter() - start

    return ranked_candidates, elapsed


# ============================================================
# RELEVANT CHUNK DIAGNOSTICS
# ============================================================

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

        reranked_candidate = reranked_lookup.get(
            chunk_index
        )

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


# ============================================================
# OPTIONAL Q15 DIAGNOSTICS
# ============================================================

def inspect_q15(reranked):

    print("\n" + "=" * 80)
    print("Q15: TOP 20 RERANKED CANDIDATES")
    print("=" * 80)

    for candidate in reranked[:20]:

        print(
            f"\nRerank position: "
            f"{candidate['rerank_rank']} | "
            f"Chunk: {candidate['chunk_index']} | "
            f"Rerank score: "
            f"{candidate['rerank_score']:.4f} | "
            f"RRF rank: {candidate['rrf_rank']} | "
            f"RRF score: {candidate['rrf_score']:.6f}"
        )

        print("\nChunk text:")
        print(candidate["text"][:700])

        print("-" * 80)


def run_reranking_depth_experiments(
    question,
    candidates,
    relevant,
    reranker
):

    experiments = {}

    for depth in RERANK_DEPTHS:

        selected = (
            candidates
            if depth == "all"
            else candidates[:depth]
        )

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

        relevant_positions = [

            {
                "chunk_index": candidate["chunk_index"],
                "rerank_rank": candidate["rerank_rank"],
                "rerank_score": candidate["rerank_score"]
            }

            for candidate in reranked

            if candidate["chunk_index"] in relevant
        ]

        experiments[label] = {
            "candidate_count": len(selected),
            "retrieved_chunks": retrieved,
            "metrics": metrics,
            "latency_seconds": round(elapsed, 4),
            "relevant_positions": relevant_positions
        }

        print(f"\nReranking depth: {label}")
        print("Candidates:", len(selected))
        print("Retrieved:", retrieved)
        print("Metrics:", metrics)
        print("Relevant positions:", relevant_positions)

    return experiments


# ============================================================
# MODEL WARM-UP
# ============================================================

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


# ============================================================
# SINGLE QUESTION EVALUATION
# ============================================================

def evaluate_question(
    question_data,
    document,
    model,
    reranker,
    cache,
    args
):

    question_id = question_data["id"]

    question = question_data["question"]

    relevant = set(
        question_data["relevant_chunks"]
    )

    chunks = document["chunks"]
    embeddings = document["embeddings"]

    # --------------------------------------------------------
    # 1. SINGLE-QUERY RETRIEVAL
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # 2. QUERY EXPANSION
    # --------------------------------------------------------

    expanded_queries, cache_hit, expansion_time = (
        get_expanded_queries(
            question,
            cache,
            refresh=args.refresh_queries
        )
    )

    print(
        "Query expansion:",
        "CACHE HIT" if cache_hit else "GENERATED"
    )

    # --------------------------------------------------------
    # 3. MULTI-QUERY RRF
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # 4. CANDIDATE RECALL
    # --------------------------------------------------------

    candidate_indices = {
        candidate["chunk_index"]
        for candidate in candidates
    }

    candidate_recall = (
        len(relevant.intersection(candidate_indices))
        / len(relevant)
        if relevant else 0.0
    )

    # --------------------------------------------------------
    # 5. FULL PIPELINE
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # 6. RELEVANT CHUNK DIAGNOSTICS
    # --------------------------------------------------------

    relevant_diagnostics = (
        get_relevant_chunk_diagnostics(
            relevant,
            candidates,
            reranked
        )
    )

    # --------------------------------------------------------
    # 7. OPTIONAL DEPTH EXPERIMENTS
    # --------------------------------------------------------

    depth_experiments = {}

    if args.diagnostics and question_id == "Q15":

        inspect_q15(reranked)

        depth_experiments = (
            run_reranking_depth_experiments(
                question,
                candidates,
                relevant,
                reranker
            )
        )

    # --------------------------------------------------------
    # 8. LATENCY
    # --------------------------------------------------------

    full_local_time = multi_time + rerank_time

    total_multi_time = (
        expansion_time + multi_time
        if expansion_time is not None
        else None
    )

    total_full_time = (
        expansion_time + full_local_time
        if expansion_time is not None
        else None
    )

    # --------------------------------------------------------
    # 9. DISPLAY RESULTS
    # --------------------------------------------------------

    print("Relevant chunks:", sorted(relevant))
    print("Candidate pool:", len(candidates))
    print(f"Candidate recall: {candidate_recall:.4f}")

    print("Single-query:", single_results)
    print("Multi-query RRF:", multi_results)
    print("Full pipeline:", final_results)
    print("Production top 5:", production_results)

    print(
        f"Full pipeline R@5: "
        f"{full_metrics['recall@5']:.4f}"
    )

    print(
        f"Full pipeline MRR@10: "
        f"{full_metrics['mrr@10']:.4f}"
    )

    print(
        f"Local pipeline latency: "
        f"{full_local_time:.3f}s"
    )

    # --------------------------------------------------------
    # 10. RETURN STRUCTURED RESULTS
    # --------------------------------------------------------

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

        "candidate_pool_size": len(candidates),

        "candidate_recall": candidate_recall,

        "relevant_chunk_diagnostics": relevant_diagnostics,

        "query_expansion": {
            "cache_hit": cache_hit,
            "queries": expanded_queries,
            "generation_seconds": expansion_time
        },

        "single_query": {
            "retrieved_chunks": single_results,
            "metrics": single_metrics,
            "latency_seconds": single_time
        },

        "multi_query": {
            "expanded_queries": expanded_queries,
            "retrieved_chunks": multi_results,
            "metrics": multi_metrics,
            "local_latency_seconds": multi_time,
            "latency_seconds": total_multi_time
        },

        "full_pipeline": {
            "retrieved_chunks": final_results,
            "production_top_5": production_results,
            "metrics": full_metrics,
            "reranking_seconds": rerank_time,
            "local_latency_seconds": full_local_time,
            "latency_seconds": total_full_time
        },

        "reranking_depth_experiments": depth_experiments
    }


# ============================================================
# AGGREGATE METRICS
# ============================================================

def average(values):

    valid_values = [
        value for value in values
        if value is not None
    ]

    if not valid_values:
        return None

    return float(np.mean(valid_values))


def calculate_group_metrics(details):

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

    averages = calculate_group_metrics(details)

    print("\n" + "=" * 85)
    print(f"{title} ({len(details)} questions)")
    print("=" * 85)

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


# ============================================================
# QUESTION GROUP ANALYSIS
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
# LATENCY ANALYSIS
# ============================================================

def calculate_latencies(details):

    return {

        "single_query_seconds": average([

            item["single_query"]["latency_seconds"]
            for item in details
        ]),

        "multi_query_local_seconds": average([

            item["multi_query"]["local_latency_seconds"]
            for item in details
        ]),

        "reranking_seconds": average([

            item["full_pipeline"]["reranking_seconds"]
            for item in details
        ]),

        "full_pipeline_local_seconds": average([

            item["full_pipeline"]["local_latency_seconds"]
            for item in details
        ]),

        "query_generation_seconds": average([

            item["query_expansion"]["generation_seconds"]
            for item in details
        ]),

        "multi_query_uncached_seconds": average([

            item["multi_query"]["latency_seconds"]
            for item in details
        ]),

        "full_pipeline_uncached_seconds": average([

            item["full_pipeline"]["latency_seconds"]
            for item in details
        ])
    }


# ============================================================
# FAILURE ANALYSIS
# ============================================================

def analyze_failures(details):

    candidate_misses = []

    top5_misses = []

    partial_retrieval = []

    top10_misses = []

    for item in details:

        question_id = item["id"]

        metrics = item["full_pipeline"]["metrics"]

        if item["candidate_recall"] < 1.0:
            candidate_misses.append(question_id)

        if metrics["recall@5"] == 0.0:
            top5_misses.append(question_id)

        elif metrics["recall@5"] < 1.0:
            partial_retrieval.append(question_id)

        if metrics["recall@10"] == 0.0:
            top10_misses.append(question_id)

    return {
        "incomplete_candidate_recall": candidate_misses,
        "complete_top5_misses": top5_misses,
        "partial_top5_retrieval": partial_retrieval,
        "complete_top10_misses": top10_misses
    }


# ============================================================
# FINAL REPORT GENERATION
# ============================================================

def generate_report(
    dataset,
    dataset_name,
    details,
    signature
):

    groups = build_question_groups(details)

    group_results = {}

    group_titles = {
        "overall": "OVERALL RETRIEVAL PERFORMANCE",
        "original_questions": "ORIGINAL QUESTIONS",
        "additional_questions": "ADDITIONAL QUESTIONS",
        "single_chunk": "SINGLE-CHUNK QUESTIONS",
        "multi_chunk": "MULTI-CHUNK QUESTIONS"
    }

    for group_name, group_details in groups.items():

        if not group_details:
            continue

        print_metric_table(
            group_titles[group_name],
            group_details
        )

        group_results[group_name] = {

            "question_count": len(group_details),

            "metrics": calculate_group_metrics(
                group_details
            ),

            "average_candidate_recall": average([

                item["candidate_recall"]
                for item in group_details
            ])
        }

    # --------------------------------------------------------
    # CANDIDATE RECALL
    # --------------------------------------------------------

    candidate_recall = average([
        item["candidate_recall"]
        for item in details
    ])

    print("\n========== CANDIDATE RETRIEVAL ==========")

    print(
        f"Average candidate recall: "
        f"{candidate_recall:.4f}"
    )

    print(
        "Average candidate pool size:",
        round(
            average([
                item["candidate_pool_size"]
                for item in details
            ]),
            2
        )
    )

    # --------------------------------------------------------
    # CACHE STATISTICS
    # --------------------------------------------------------

    cache_hits = sum(
        item["query_expansion"]["cache_hit"]
        for item in details
    )

    generated = len(details) - cache_hits

    print("\n========== QUERY CACHE ==========")
    print("Cache hits:", cache_hits)
    print("Generated expansions:", generated)

    # --------------------------------------------------------
    # LATENCY
    # --------------------------------------------------------

    latencies = calculate_latencies(details)

    print("\n========== AVERAGE LATENCY ==========")

    for name, value in latencies.items():

        if value is None:
            print(f"{name}: N/A")
        else:
            print(f"{name}: {value:.4f}s")

    # --------------------------------------------------------
    # FAILURE ANALYSIS
    # --------------------------------------------------------

    failures = analyze_failures(details)

    print("\n========== FAILURE ANALYSIS ==========")

    print(
        "Incomplete candidate recall:",
        failures["incomplete_candidate_recall"]
    )

    print(
        "Complete top-5 misses:",
        failures["complete_top5_misses"]
    )

    print(
        "Partial top-5 retrieval:",
        failures["partial_top5_retrieval"]
    )

    print(
        "Complete top-10 misses:",
        failures["complete_top10_misses"]
    )

    return {

        "document": dataset["document"],

        "dataset": dataset_name,

        "total_questions": len(details),

        "configuration": signature,

        "candidate_k": CANDIDATE_K,

        "metric_k": METRIC_K,

        "production_k": FINAL_K,

        "averages": group_results["overall"]["metrics"],

        "group_results": group_results,

        "average_candidate_recall": candidate_recall,

        "average_latencies": latencies,

        "cache_statistics": {
            "cache_hits": cache_hits,
            "generated_expansions": generated
        },

        "failure_analysis": failures,

        "details": details
    }


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    args = parse_arguments()

    dataset_name = args.dataset

    output_path = (
        EVALUATION_DIR /
        f"results_{dataset_name}.json"
    )

    checkpoint_path = (
        EVALUATION_DIR /
        f"checkpoint_{dataset_name}.json"
    )

    print("\n" + "=" * 85)
    print("DOCUMIND RETRIEVAL EVALUATION")
    print("=" * 85)

    # --------------------------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------------------------

    dataset = load_dataset(dataset_name)

    questions = dataset["questions"]

    # --------------------------------------------------------
    # 2. LOAD DOCUMENT
    # --------------------------------------------------------

    document, document_path = load_document()

    validate_document(
        document,
        questions
    )

    # --------------------------------------------------------
    # 3. LOAD QUERY CACHE
    # --------------------------------------------------------

    cache = load_query_cache()

    # --------------------------------------------------------
    # 4. LOAD CHECKPOINT
    # --------------------------------------------------------

    signature = build_experiment_signature(
        dataset_name,
        document_path,
        args.diagnostics
    )

    detailed_results = load_checkpoint(
        checkpoint_path,
        signature,
        fresh=args.fresh or args.refresh_queries
    )

    completed_ids = {
        item["id"] for item in detailed_results
    }

    expected_ids = {
        item["id"] for item in questions
    }

    if (
        len(completed_ids) != len(detailed_results)
        or not completed_ids.issubset(expected_ids)
    ):

        raise ValueError(
            "Invalid checkpoint. Restart with --fresh."
        )

    print(
        "Remaining questions:",
        len(questions) - len(completed_ids)
    )

    # --------------------------------------------------------
    # 5. LOAD MODELS
    # --------------------------------------------------------

    if len(completed_ids) < len(questions):

        print("\nLoading models...")

        model = load_embedding_model()

        reranker = CrossEncoder(RERANKER_NAME)

        print("Models loaded successfully.")

        warmup_models(model, reranker)

    # --------------------------------------------------------
    # 6. EVALUATION LOOP
    # --------------------------------------------------------

    try:

        for position, question_data in enumerate(
            questions,
            start=1
        ):

            question_id = question_data["id"]

            if question_id in completed_ids:
                continue

            print("\n" + "=" * 85)

            print(
                f"{position}/{len(questions)} | "
                f"{question_id}: "
                f"{question_data['question']}"
            )

            print("=" * 85)

            result = evaluate_question(
                question_data,
                document,
                model,
                reranker,
                cache,
                args
            )

            detailed_results.append(result)

            completed_ids.add(question_id)

            # Save progress after every question
            save_checkpoint(
                checkpoint_path,
                signature,
                detailed_results
            )

            print(
                f"Progress saved: "
                f"{len(detailed_results)}/{len(questions)}"
            )

    except KeyboardInterrupt:

        print("\nEvaluation interrupted.")
        print("Completed questions have been preserved.")
        print("Run again to resume.")

        return

    # --------------------------------------------------------
    # 7. GENERATE FINAL REPORT
    # --------------------------------------------------------

    detailed_results.sort(
        key=lambda item: int(item["id"][1:])
    )

    report = generate_report(
        dataset,
        dataset_name,
        detailed_results,
        signature
    )

    # --------------------------------------------------------
    # 8. SAVE RESULTS
    # --------------------------------------------------------

    save_json(output_path, report)

    # Remove checkpoint only after successful completion
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    print("\n" + "=" * 85)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 85)

    print("Results saved to:", output_path)


if __name__ == "__main__":
    main()