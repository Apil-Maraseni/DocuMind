import re
import time

from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

from src.embeddings import (
    load_embedding_model,
    generate_embeddings
)

from src.hybrid_retriever import hybrid_retrieve

from evaluation.compare_single_query_depth import (
    load_dataset,
    load_document,
    calculate_metrics,
    calculate_candidate_recall,
    get_relevant_ranks,
    rerank_candidates,
    save_json,
    load_json
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "evaluation"

OUTPUT_PATH = (
    EVALUATION_DIR /
    "contextual_enrichment_comparison.json"
)

PREVIOUS_RESULTS_PATH = (
    EVALUATION_DIR /
    "single_query_depth_comparison.json"
)

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_K = 40
FINAL_K = 5
METRIC_K = 10

METRIC_NAMES = [
    "precision@5",
    "recall@5",
    "recall@10",
    "mrr@10"
]

CONFIGURATIONS = {

    "A - Baseline": (
        "original",
        "original"
    ),

    "B - Reranker enrichment": (
        "original",
        "enriched"
    ),

    "C - Retrieval enrichment": (
        "enriched",
        "original"
    ),

    "D - Full enrichment": (
        "enriched",
        "enriched"
    )
}

DIAGNOSTIC_QUESTIONS = {
    "Q03", "Q04", "Q15", "Q16",
    "Q33", "Q34", "Q36", "Q72"
}


# ============================================================
# HEADING DETECTION
# ============================================================

def extract_heading(text):
    """
    Extract a numbered section heading from the first line.

    Level-one headings are excluded because several of them
    originate from the table of contents in Sample.pdf.
    """

    if not text or not text.strip():
        return None

    first_line = text.strip().splitlines()[0].strip()

    # Avoid unusually long lines.
    if len(first_line) > 150:
        return None

    # Ignore table-of-contents dot leaders.
    if re.search(r"(?:\.\s*){3,}", first_line):
        return None

    match = re.fullmatch(
        r"(\d+(?:\.\d+)+)\s+([A-Z].*)",
        first_line
    )

    if not match:
        return None

    section_number = match.group(1)

    title = match.group(2).strip()

    return {

        "number": section_number,

        "title": title,

        "heading": first_line,

        "level": len(section_number.split("."))
    }


# ============================================================
# BUILD SECTION INDEX
# ============================================================

def build_section_index(chunks):
    """
    Build a lookup of section numbers and their headings.

    Ambiguous section numbers are excluded.
    """

    heading_candidates = {}

    for index, chunk in enumerate(chunks):

        heading = extract_heading(
            chunk["text"]
        )

        if heading is None:
            continue

        number = heading["number"]

        if number not in heading_candidates:
            heading_candidates[number] = {}

        title = heading["heading"]

        if title not in heading_candidates[number]:

            heading_candidates[number][title] = index

    section_index = {}

    ambiguous_sections = {}

    for number, candidates in heading_candidates.items():

        if len(candidates) != 1:

            ambiguous_sections[number] = list(
                candidates.keys()
            )

            continue

        heading, index = next(
            iter(candidates.items())
        )

        section_index[number] = {

            "heading": heading,

            "first_chunk": index
        }

    return section_index, ambiguous_sections


# ============================================================
# PARENT HEADING RESOLUTION
# ============================================================

def get_parent_headings(
    heading,
    section_index,
    chunk_index
):
    """
    Recover available parent headings using section numbers.

    Example:
        4.5.4 -> 4.5 Random Forest
    """

    if heading is None:
        return []

    parts = heading["number"].split(".")

    parents = []

    # Skip level-one headings.
    for level in range(2, len(parts)):

        parent_number = ".".join(
            parts[:level]
        )

        parent = section_index.get(parent_number)

        if parent is None:
            continue

        # A parent must occur before its child.
        if parent["first_chunk"] >= chunk_index:
            continue

        parents.append(
            parent["heading"]
        )

    return parents


# ============================================================
# CONTEXTUAL CHUNK ENRICHMENT
# ============================================================

def enrich_chunks(original_chunks):
    """
    Create enriched copies without modifying original chunks,
    chunk indices, page metadata or highlighting coordinates.
    """

    section_index, ambiguous_sections = (
        build_section_index(original_chunks)
    )

    enriched_chunks = []

    enrichment_details = []

    enriched_count = 0

    for index, chunk in enumerate(original_chunks):

        original_text = chunk["text"]

        heading = extract_heading(
            original_text
        )

        parents = get_parent_headings(
            heading,
            section_index,
            index
        )

        enriched = chunk.copy()

        if parents:

            prefix = "\n".join(parents)

            enriched_text = (
                prefix + "\n" + original_text
            )

            enriched["text"] = enriched_text

            enriched_count += 1

        else:

            enriched["text"] = original_text

        enriched_chunks.append(enriched)

        enrichment_details.append({

            "chunk_index": index,

            "heading": (
                heading["heading"]
                if heading else None
            ),

            "parent_headings": parents,

            "enriched": bool(parents)
        })

    print("\n========== ENRICHMENT SUMMARY ==========")

    print("Original chunks:", len(original_chunks))

    print("Enriched chunks:", enriched_count)

    print(
        "Unchanged chunks:",
        len(original_chunks) - enriched_count
    )

    print(
        "Unique section numbers:",
        len(section_index)
    )

    print(
        "Ambiguous section numbers:",
        len(ambiguous_sections)
    )

    print("========================================")

    return (
        enriched_chunks,
        enrichment_details,
        section_index,
        ambiguous_sections
    )


# ============================================================
# TOKEN LENGTH VALIDATION
# ============================================================

def validate_token_lengths(
    original_chunks,
    enriched_chunks,
    model
):

    def count_tokens(text):

        return len(
            model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False
            )["input_ids"]
        )

    original_lengths = [
        count_tokens(chunk["text"])
        for chunk in original_chunks
    ]

    enriched_lengths = [
        count_tokens(chunk["text"])
        for chunk in enriched_chunks
    ]

    model_limit = model.max_seq_length

    original_exceeded = [
        index
        for index, length in enumerate(original_lengths)
        if length > model_limit
    ]

    enriched_exceeded = [
        index
        for index, length in enumerate(enriched_lengths)
        if length > model_limit
    ]

    print("\n========== TOKEN VALIDATION ==========")

    print("Model token limit:", model_limit)

    print(
        "Maximum original tokens:",
        max(original_lengths)
    )

    print(
        "Maximum enriched tokens:",
        max(enriched_lengths)
    )

    print(
        "Original chunks exceeding limit:",
        original_exceeded
    )

    print(
        "Enriched chunks exceeding limit:",
        enriched_exceeded
    )

    print("======================================")

    if enriched_exceeded:

        raise ValueError(
            "Enriched chunks exceed the embedding model's "
            "token limit. Review enrichment before continuing."
        )

    return {

        "model_limit": model_limit,

        "max_original_tokens": max(original_lengths),

        "max_enriched_tokens": max(enriched_lengths),

        "original_exceeded": original_exceeded,

        "enriched_exceeded": enriched_exceeded
    }


# ============================================================
# DISPLAY EXAMPLE CHUNKS
# ============================================================

def display_enrichment_examples(
    original_chunks,
    enriched_chunks
):

    example_indices = [
        99, 103, 104, 108, 111, 112
    ]

    for index in example_indices:

        if index >= len(original_chunks):
            continue

        print("\n" + "=" * 75)

        print(f"CHUNK {index}")

        print("=" * 75)

        print("\nOriginal:")

        print(
            original_chunks[index]["text"][:250]
        )

        print("\nEnriched:")

        print(
            enriched_chunks[index]["text"][:250]
        )


# ============================================================
# HYBRID RETRIEVAL
# ============================================================

def retrieve_candidates(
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
# PREPARE RERANKING TEXT
# ============================================================

def prepare_reranking_candidates(
    candidates,
    target_chunks
):
    """
    Retain the same candidate IDs while changing only the
    text supplied to the cross-encoder.
    """

    prepared = []

    for candidate in candidates:

        index = candidate["chunk_index"]

        updated = candidate.copy()

        updated["text"] = (
            target_chunks[index]["text"]
        )

        prepared.append(updated)

    return prepared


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
# EVALUATE ONE QUESTION
# ============================================================

def evaluate_question(
    item,
    original_chunks,
    enriched_chunks,
    original_embeddings,
    enriched_embeddings,
    model,
    reranker
):

    question_id = item["id"]

    question = item["question"]

    relevant = set(item["relevant_chunks"])

    # --------------------------------------------------------
    # 1. ORIGINAL RETRIEVAL
    # --------------------------------------------------------

    original_candidates, original_time = (
        retrieve_candidates(
            question,
            original_chunks,
            original_embeddings,
            model
        )
    )

    # --------------------------------------------------------
    # 2. ENRICHED RETRIEVAL
    # --------------------------------------------------------

    enriched_candidates, enriched_time = (
        retrieve_candidates(
            question,
            enriched_chunks,
            enriched_embeddings,
            model
        )
    )

    retrieval_options = {

        "original": (
            original_candidates,
            original_time
        ),

        "enriched": (
            enriched_candidates,
            enriched_time
        )
    }

    chunk_options = {

        "original": original_chunks,

        "enriched": enriched_chunks
    }

    question_results = {}

    # --------------------------------------------------------
    # 3. EVALUATE FOUR CONFIGURATIONS
    # --------------------------------------------------------

    for name, configuration in CONFIGURATIONS.items():

        retrieval_type, reranking_type = configuration

        candidates, retrieval_time = (
            retrieval_options[retrieval_type]
        )

        target_chunks = chunk_options[reranking_type]

        prepared = prepare_reranking_candidates(
            candidates,
            target_chunks
        )

        ranked, reranking_time = rerank_candidates(
            question,
            prepared,
            reranker
        )

        retrieved = [
            candidate["chunk_index"]
            for candidate in ranked
        ]

        metrics = calculate_metrics(
            retrieved,
            relevant
        )

        candidate_recall = calculate_candidate_recall(
            candidates,
            relevant
        )

        candidate_ranks = get_relevant_ranks(
            candidates,
            relevant
        )

        reranked_ranks = get_relevant_ranks(
            ranked,
            relevant
        )

        top_candidates = [

            {

                "chunk_index": candidate["chunk_index"],

                "rerank_score": candidate["rerank_score"]
            }

            for candidate in ranked[:METRIC_K]
        ]

        question_results[name] = {

            "candidate_recall": candidate_recall,

            "candidate_relevant_ranks": candidate_ranks,

            "reranked_relevant_ranks": reranked_ranks,

            "retrieved_chunks": retrieved[:METRIC_K],

            "production_top_5": retrieved[:FINAL_K],

            "top_candidates": top_candidates,

            "metrics": metrics,

            "retrieval_seconds": retrieval_time,

            "reranking_seconds": reranking_time,

            "total_seconds": (
                retrieval_time + reranking_time
            )
        }

        print(
            f"{name:<29}"
            f"R@5: {metrics['recall@5']:.4f}  "
            f"MRR: {metrics['mrr@10']:.4f}  "
            f"Ranks: {reranked_ranks}"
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

        "configurations": question_results
    }


# ============================================================
# AGGREGATE METRICS
# ============================================================

def average(values):

    return float(np.mean(values)) if values else None


def aggregate_results(details):

    aggregate = {}

    for name in CONFIGURATIONS:

        results = [
            item["configurations"][name]
            for item in details
        ]

        metrics = {}

        for metric in METRIC_NAMES:

            metrics[metric] = average([

                result["metrics"][metric]
                for result in results
            ])

        aggregate[name] = {

            "candidate_recall": average([

                result["candidate_recall"]
                for result in results
            ]),

            "metrics": metrics,

            "mean_latency_seconds": average([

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
# DISPLAY METRIC TABLE
# ============================================================

def print_metric_table(title, details, results):

    print("\n" + "=" * 105)

    print(f"{title} ({len(details)} questions)")

    print("=" * 105)

    print(
        f"\n{'Configuration':<30}"
        f"{'Cand.R':<11}"
        f"{'P@5':<11}"
        f"{'R@5':<11}"
        f"{'R@10':<11}"
        f"{'MRR@10':<11}"
        f"{'Time(s)':<11}"
    )

    print("-" * 96)

    for name, result in results.items():

        metrics = result["metrics"]

        print(
            f"{name:<30}"
            f"{result['candidate_recall']:<11.4f}"
            f"{metrics['precision@5']:<11.4f}"
            f"{metrics['recall@5']:<11.4f}"
            f"{metrics['recall@10']:<11.4f}"
            f"{metrics['mrr@10']:<11.4f}"
            f"{result['mean_latency_seconds']:<11.4f}"
        )

    print("=" * 105)


# ============================================================
# QUESTION-LEVEL IMPACT
# ============================================================

def analyze_impact(details):

    baseline_name = "A - Baseline"

    impact = {}

    for name in CONFIGURATIONS:

        if name == baseline_name:
            continue

        impact[name] = {}

        for metric in METRIC_NAMES:

            improved = []
            degraded = []
            unchanged = []

            for item in details:

                configurations = item["configurations"]

                baseline = (
                    configurations[baseline_name]
                    ["metrics"][metric]
                )

                current = (
                    configurations[name]
                    ["metrics"][metric]
                )

                difference = current - baseline

                if difference > 1e-9:

                    improved.append(item["id"])

                elif difference < -1e-9:

                    degraded.append(item["id"])

                else:

                    unchanged.append(item["id"])

            impact[name][metric] = {

                "improved": improved,

                "degraded": degraded,

                "unchanged": unchanged
            }

    return impact


def print_impact(impact):

    print("\n" + "=" * 90)

    print("QUESTION-LEVEL IMPACT AGAINST BASELINE")

    print("=" * 90)

    for name, metrics in impact.items():

        print(f"\n{name}")

        for metric, result in metrics.items():

            print(
                f"{metric:<15}"
                f"Improved: {len(result['improved']):<5}"
                f"Degraded: {len(result['degraded']):<5}"
                f"Unchanged: {len(result['unchanged'])}"
            )

            if result["improved"]:

                print("  Improved:", result["improved"])

            if result["degraded"]:

                print("  Degraded:", result["degraded"])


# ============================================================
# DIAGNOSTIC QUESTIONS
# ============================================================

def print_diagnostics(details):

    print("\n" + "=" * 90)

    print("TARGETED QUESTION DIAGNOSTICS")

    print("=" * 90)

    for item in details:

        if item["id"] not in DIAGNOSTIC_QUESTIONS:
            continue

        print("\n" + "-" * 80)

        print(item["id"], "|", item["question"])

        print("Relevant chunks:", item["relevant_chunks"])

        for name, result in item["configurations"].items():

            print(f"\n{name}")

            print(
                "Candidate ranks:",
                result["candidate_relevant_ranks"]
            )

            print(
                "Reranked ranks:",
                result["reranked_relevant_ranks"]
            )

            print(
                "Top 5:",
                result["production_top_5"]
            )


# ============================================================
# BASELINE VERIFICATION
# ============================================================

def verify_baseline(details):

    if not PREVIOUS_RESULTS_PATH.exists():

        return {
            "status": "Previous results unavailable"
        }

    previous = load_json(PREVIOUS_RESULTS_PATH)

    previous_lookup = {

        item["id"]: item

        for item in previous["details"]
    }

    changed_questions = []

    for item in details:

        previous_item = previous_lookup.get(
            item["id"]
        )

        if previous_item is None:

            return {
                "status": "Dataset mismatch"
            }

        if (
            previous_item["question"] != item["question"]
            or sorted(previous_item["relevant_chunks"])
            != item["relevant_chunks"]
        ):

            return {
                "status": "Dataset mismatch"
            }

        old_metrics = (
            previous_item["depths"][str(CANDIDATE_K)]
            ["metrics"]
        )

        current_metrics = (
            item["configurations"]["A - Baseline"]
            ["metrics"]
        )

        if any(

            abs(old_metrics[key] - current_metrics[key])
            > 1e-9

            for key in METRIC_NAMES
        ):

            changed_questions.append(item["id"])

    return {

        "status": (
            "Matched"
            if not changed_questions
            else "Different"
        ),

        "changed_questions": changed_questions
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("\n" + "=" * 90)

    print("DOCUMIND CONTEXTUAL ENRICHMENT EXPERIMENT")

    print("=" * 90)

    # --------------------------------------------------------
    # 1. LOAD DATASET AND DOCUMENT
    # --------------------------------------------------------

    dataset = load_dataset()

    questions = dataset["questions"]

    document, _ = load_document()

    original_chunks = document["chunks"]

    original_embeddings = document["embeddings"]

    # --------------------------------------------------------
    # 2. ENRICH EXISTING CHUNKS
    # --------------------------------------------------------

    (
        enriched_chunks,
        enrichment_details,
        section_index,
        ambiguous_sections
    ) = enrich_chunks(original_chunks)

    display_enrichment_examples(
        original_chunks,
        enriched_chunks
    )

    # --------------------------------------------------------
    # 3. LOAD MODELS
    # --------------------------------------------------------

    print("\nLoading models...")

    model = load_embedding_model()

    reranker = CrossEncoder(RERANKER_NAME)

    warmup_models(model, reranker)

    # --------------------------------------------------------
    # 4. VALIDATE TOKEN LENGTHS
    # --------------------------------------------------------

    token_validation = validate_token_lengths(
        original_chunks,
        enriched_chunks,
        model
    )

    # --------------------------------------------------------
    # 5. GENERATE TEMPORARY ENRICHED EMBEDDINGS
    # --------------------------------------------------------

    print("\nGenerating enriched embeddings...")

    embedding_start = time.perf_counter()

    enriched_embeddings = generate_embeddings(
        enriched_chunks,
        model
    )

    embedding_time = (
        time.perf_counter() - embedding_start
    )

    print(
        f"Enriched embedding generation: "
        f"{embedding_time:.2f}s"
    )

    # --------------------------------------------------------
    # 6. EVALUATION
    # --------------------------------------------------------

    detailed_results = []

    for position, item in enumerate(
        questions,
        start=1
    ):

        print("\n" + "=" * 90)

        print(
            f"{position}/{len(questions)} | "
            f"{item['id']}: {item['question']}"
        )

        print("=" * 90)

        result = evaluate_question(
            item,
            original_chunks,
            enriched_chunks,
            original_embeddings,
            enriched_embeddings,
            model,
            reranker
        )

        detailed_results.append(result)

    # --------------------------------------------------------
    # 7. GROUP-WISE RESULTS
    # --------------------------------------------------------

    groups = build_question_groups(
        detailed_results
    )

    titles = {

        "overall": "OVERALL CONTEXTUAL ENRICHMENT COMPARISON",

        "original_questions": "ORIGINAL QUESTIONS",

        "additional_questions": "ADDITIONAL QUESTIONS",

        "single_chunk": "SINGLE-CHUNK QUESTIONS",

        "multi_chunk": "MULTI-CHUNK QUESTIONS"
    }

    group_results = {}

    for name, group in groups.items():

        if not group:
            continue

        aggregate = aggregate_results(group)

        print_metric_table(
            titles[name],
            group,
            aggregate
        )

        group_results[name] = {

            "question_count": len(group),

            "results": aggregate
        }

    # --------------------------------------------------------
    # 8. QUESTION-LEVEL IMPACT
    # --------------------------------------------------------

    impact = analyze_impact(detailed_results)

    print_impact(impact)

    # --------------------------------------------------------
    # 9. TARGETED DIAGNOSTICS
    # --------------------------------------------------------

    print_diagnostics(detailed_results)

    # --------------------------------------------------------
    # 10. BASELINE VERIFICATION
    # --------------------------------------------------------

    baseline_verification = verify_baseline(
        detailed_results
    )

    print("\n========== BASELINE VERIFICATION ==========")

    print("Status:", baseline_verification["status"])

    print(
        "Changed questions:",
        baseline_verification.get(
            "changed_questions",
            []
        )
    )

    # --------------------------------------------------------
    # 11. SAVE RESULTS
    # --------------------------------------------------------

    output = {

        "configuration": {

            "document": document["filename"],

            "total_questions": len(questions),

            "candidate_depth": CANDIDATE_K,

            "final_k": FINAL_K,

            "metric_k": METRIC_K,

            "reranker": RERANKER_NAME,

            "gemini_requests": 0
        },

        "enrichment_summary": {

            "total_chunks": len(original_chunks),

            "enriched_chunks": sum(

                item["enriched"]
                for item in enrichment_details
            ),

            "section_index": section_index,

            "ambiguous_sections": ambiguous_sections,

            "embedding_generation_seconds": embedding_time
        },

        "token_validation": token_validation,

        "enrichment_details": enrichment_details,

        "group_results": group_results,

        "question_impact": impact,

        "baseline_verification": baseline_verification,

        "details": detailed_results
    }

    save_json(OUTPUT_PATH, output)

    print("\n" + "=" * 90)

    print("CONTEXTUAL ENRICHMENT EXPERIMENT COMPLETED")

    print("=" * 90)

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()