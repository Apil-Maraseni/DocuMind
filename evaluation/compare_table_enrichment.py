import re
import time

from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

from src.context_enricher import (
    build_context_index,
    enrich_candidate
)

from evaluation.compare_single_query_depth import (
    load_json,
    save_json,
    calculate_metrics
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "evaluation"

CHUNKS_PATH = (
    EVALUATION_DIR / "sample_chunks.json"
)

DATASET_PATH = (
    EVALUATION_DIR / "dataset_expanded.json"
)

DEPTH_RESULTS_PATH = (
    EVALUATION_DIR / "single_query_depth_comparison.json"
)

CONTEXT_RESULTS_PATH = (
    EVALUATION_DIR / "contextual_enrichment_comparison.json"
)

OUTPUT_PATH = (
    EVALUATION_DIR / "table_enrichment_comparison.json"
)

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_K = 40

FINAL_K = 5

METRIC_K = 10

MAX_TABLE_CHUNKS = 6

ADJACENT_WORDS = 35

METRIC_NAMES = [
    "precision@5",
    "recall@5",
    "recall@10",
    "mrr@10"
]

STRATEGY_E = "E - Header + table expansion"

CONFIGURATIONS = [
    "A - Baseline",
    "B - Adjacent enrichment",
    "C - Table header enrichment",
    "D - Table reconstruction",
    STRATEGY_E
]

DIAGNOSTIC_QUESTIONS = {
    "Q03",
    "Q04",
    "Q14",
    "Q15",
    "Q16",
    "Q33",
    "Q34",
    "Q36",
    "Q43",
    "Q72"
}


# ============================================================
# TABLE DETECTION
# ============================================================

TABLE_PATTERN = re.compile(
    r"^Table\s+(\d+(?:\.\d+)*)\s*[:.-]\s*(.+)$",
    re.IGNORECASE
)

SECTION_PATTERN = re.compile(
    r"^\d+(?:\.\d+)+\s+[A-Z].*$"
)

DOT_LEADER_PATTERN = re.compile(
    r"(?:\.\s*){3,}"
)


def get_section_heading(text):

    if not text or not text.strip():
        return None

    first_line = text.strip().splitlines()[0].strip()

    if SECTION_PATTERN.fullmatch(first_line):
        return first_line

    return None


def remove_section_heading(text):

    heading = get_section_heading(text)

    if heading is None:
        return text.strip()

    lines = text.strip().splitlines()

    return "\n".join(lines[1:]).strip()


def detect_table(text):
    """
    Detect the first table caption and the first non-empty
    line following that caption.
    """

    lines = text.splitlines()

    for position, line in enumerate(lines):

        line = line.strip()

        match = TABLE_PATTERN.fullmatch(line)

        if not match:
            continue

        if DOT_LEADER_PATTERN.search(line):
            continue

        remaining_lines = [

            value.strip()

            for value in lines[position + 1:]

            if value.strip()
        ]

        header = (
            remaining_lines[0]
            if remaining_lines else ""
        )

        return {

            "number": match.group(1),

            "title": match.group(2),

            "caption": line,

            "header": header,

            "table_text": "\n".join(
                lines[position:]
            ).strip()
        }

    return None


# ============================================================
# TABLE INDEX CONSTRUCTION
# ============================================================

def build_table_index(chunks):
    """
    Identify possible table continuation chunks.

    Initial heuristic:
    - A table begins with a numbered table caption.
    - Continuations share the same section heading.
    - A new table caption terminates the previous group.
    - A maximum group length prevents unrestricted expansion.
    """

    tables = {}

    chunk_to_table = {}

    for index, chunk in enumerate(chunks):

        detected = detect_table(
            chunk["text"]
        )

        if detected is None:
            continue

        heading = get_section_heading(
            chunk["text"]
        )

        members = [index]

        if heading is not None:

            for next_index in range(
                index + 1,
                min(
                    len(chunks),
                    index + MAX_TABLE_CHUNKS
                )
            ):

                next_chunk = chunks[next_index]

                next_heading = get_section_heading(
                    next_chunk["text"]
                )

                if next_heading != heading:
                    break

                if detect_table(next_chunk["text"]):
                    break

                members.append(next_index)

        # Use the starting chunk as the unique table ID.

        table_id = str(index)

        tables[table_id] = {

            "table_number": detected["number"],

            "title": detected["title"],

            "caption": detected["caption"],

            "header": detected["header"],

            "section_heading": heading,

            "chunk_indices": members,

            "first_table_text": detected["table_text"]
        }

        for member in members:

            chunk_to_table[member] = table_id

    return tables, chunk_to_table


# ============================================================
# TABLE INDEX DISPLAY
# ============================================================

def display_tables(tables):

    print("\n" + "=" * 80)

    print("DETECTED TABLE GROUPS")

    print("=" * 80)

    for table in tables.values():

        print(
            f"\nTable {table['table_number']}: "
            f"{table['title']}"
        )

        print(
            "Section:",
            table["section_heading"]
        )

        print(
            "Header:",
            table["header"]
        )

        print(
            "Chunk indices:",
            table["chunk_indices"]
        )

        print(
            "Total fragments:",
            len(table["chunk_indices"])
        )


# ============================================================
# LOAD EXPERIMENT DATA
# ============================================================

def load_experiment_data():

    chunks = load_json(CHUNKS_PATH)

    dataset = load_json(DATASET_PATH)

    previous = load_json(DEPTH_RESULTS_PATH)

    questions = dataset["questions"]

    if len(questions) != 75:

        raise ValueError(
            "Expected the 75-question benchmark."
        )

    if any(
        chunk["chunk_index"] != position
        for position, chunk in enumerate(chunks)
    ):

        raise ValueError(
            "Chunk indices are not sequential."
        )

    previous_lookup = {

        item["id"]: item

        for item in previous["details"]
    }

    candidate_lookup = {}

    for question in questions:

        question_id = question["id"]

        previous_item = previous_lookup[question_id]

        if (
            previous_item["question"] != question["question"]

            or sorted(previous_item["relevant_chunks"])
            != sorted(question["relevant_chunks"])
        ):

            raise ValueError(
                f"Dataset mismatch for {question_id}."
            )

        indices = previous_item[
            "depths"
        ][str(CANDIDATE_K)]["candidate_indices"]

        if len(indices) != CANDIDATE_K:

            raise ValueError(
                f"Incorrect candidate count for {question_id}."
            )

        if len(set(indices)) != len(indices):

            raise ValueError(
                f"Duplicate candidate indices for {question_id}."
            )

        if any(
            index < 0 or index >= len(chunks)
            for index in indices
        ):

            raise ValueError(
                f"Invalid candidate index for {question_id}."
            )

        candidate_lookup[question_id] = indices

    print("\n========== EXPERIMENT DATA ==========")

    print("Document:", dataset["document"])

    print("Total chunks:", len(chunks))

    print("Total questions:", len(questions))

    print("Candidate depth:", CANDIDATE_K)

    print("Gemini API requests: 0")

    print("=====================================")

    return chunks, questions, candidate_lookup


# ============================================================
# HIERARCHICAL BASELINE
# ============================================================

def build_baseline_texts(chunks, context_index):

    baseline_texts = {}

    for index, chunk in enumerate(chunks):

        candidate = {

            "chunk_index": index,

            "text": chunk["text"]
        }

        enriched = enrich_candidate(
            candidate,
            context_index
        )

        baseline_texts[index] = enriched["text"]

    return baseline_texts


# ============================================================
# ADJACENT CONTEXT ENRICHMENT
# ============================================================

def build_adjacent_text(
    index,
    chunks,
    baseline_texts
):

    parts = [baseline_texts[index]]

    if index > 0:

        previous_text = remove_section_heading(
            chunks[index - 1]["text"]
        )

        previous_words = previous_text.split()

        if previous_words:

            parts.append(

                "Previous context:\n"

                + " ".join(
                    previous_words[-ADJACENT_WORDS:]
                )
            )

    if index + 1 < len(chunks):

        next_text = remove_section_heading(
            chunks[index + 1]["text"]
        )

        next_words = next_text.split()

        if next_words:

            parts.append(

                "Following context:\n"

                + " ".join(
                    next_words[:ADJACENT_WORDS]
                )
            )

    return "\n\n".join(parts)


# ============================================================
# TABLE HEADER ENRICHMENT
# ============================================================

def build_header_text(
    index,
    baseline_texts,
    tables,
    chunk_to_table
):

    table_id = chunk_to_table.get(index)

    if table_id is None:
        return baseline_texts[index]

    table = tables[table_id]

    # The starting chunk already contains the header.

    if index == table["chunk_indices"][0]:
        return baseline_texts[index]

    parts = [

        table["caption"],

        table["header"],

        baseline_texts[index]
    ]

    return "\n\n".join(
        part for part in parts if part
    )


# ============================================================
# TABLE RECONSTRUCTION
# ============================================================

def build_reconstructed_text(
    index,
    chunks,
    baseline_texts,
    tables,
    chunk_to_table
):

    table_id = chunk_to_table.get(index)

    if table_id is None:
        return baseline_texts[index]

    table = tables[table_id]

    members = table["chunk_indices"]

    if len(members) == 1:
        return baseline_texts[index]

    # Prioritize the caption and header, then the current
    # fragment, followed by related table fragments.

    parts = [

        table["caption"],

        table["header"]
    ]

    ordered_members = [

        index,

        *[
            member for member in members
            if member != index
        ]
    ]

    for member in ordered_members:

        if member == members[0]:

            fragment = table["first_table_text"]

            lines = [

                line.strip()

                for line in fragment.splitlines()

                if line.strip()
            ]

            # Remove the already supplied caption and header.

            fragment = "\n".join(lines[2:])

        else:

            fragment = remove_section_heading(
                chunks[member]["text"]
            )

        if fragment:

            parts.append(fragment)

    # Preserve the original leading chunk's non-table
    # information for questions about the surrounding section.

    if index == members[0]:

        original = baseline_texts[index]

        caption = table["caption"]

        before_table = original.split(
            caption,
            1
        )[0].strip()

        if before_table:
            parts.append(before_table)

    return "\n\n".join(
        part for part in parts if part
    )


# ============================================================
# PREPARE CONFIGURATION TEXTS
# ============================================================

def prepare_configuration_texts(
    chunks,
    baseline_texts,
    tables,
    chunk_to_table
):

    prepared = {

        name: {}

        for name in CONFIGURATIONS
    }

    for index in range(len(chunks)):

        prepared["A - Baseline"][index] = (
            baseline_texts[index]
        )

        prepared["B - Adjacent enrichment"][index] = (
            build_adjacent_text(
                index,
                chunks,
                baseline_texts
            )
        )

        prepared["C - Table header enrichment"][index] = (
            build_header_text(
                index,
                baseline_texts,
                tables,
                chunk_to_table
            )
        )

        prepared["D - Table reconstruction"][index] = (
            build_reconstructed_text(
                index,
                chunks,
                baseline_texts,
                tables,
                chunk_to_table
            )
        )

    # Identical inputs to C. Time a separate prediction pass for E.
    prepared[STRATEGY_E] = prepared["C - Table header enrichment"]
    return prepared


# ============================================================
# CROSS-ENCODER TOKEN VALIDATION
# ============================================================

def get_reranker_limit(reranker):

    tokenizer = reranker.tokenizer

    possible_limits = [

        getattr(reranker, "max_length", None),

        getattr(tokenizer, "model_max_length", None)
    ]

    model = getattr(reranker, "model", None)

    config = getattr(model, "config", None)

    possible_limits.append(
        getattr(config, "max_position_embeddings", None)
    )

    valid_limits = [

        int(value)

        for value in possible_limits

        if isinstance(value, (int, float))
        and 0 < value < 100000
    ]

    if not valid_limits:

        raise ValueError(
            "Could not determine cross-encoder token limit."
        )

    return min(valid_limits)


def count_pair_tokens(
    tokenizer,
    question,
    text
):

    encoded = tokenizer(

        question,

        text,

        add_special_tokens=True,

        truncation=False,

        verbose=False
    )

    return len(encoded["input_ids"])


# ============================================================
# CROSS-ENCODER RERANKING
# ============================================================

def rerank(
    question,
    candidate_indices,
    texts,
    reranker,
    token_limit
):

    pairs = [

        [question, texts[index]]

        for index in candidate_indices
    ]

    token_lengths = [

        count_pair_tokens(
            reranker.tokenizer,
            question,
            texts[index]
        )

        for index in candidate_indices
    ]

    truncated_indices = [

        index

        for index, length in zip(
            candidate_indices,
            token_lengths
        )

        if length > token_limit
    ]

    start = time.perf_counter()

    scores = reranker.predict(pairs)

    elapsed = time.perf_counter() - start

    if len(scores) != len(candidate_indices):

        raise ValueError(
            "Unexpected number of reranker scores."
        )

    ranked = [

        {

            "chunk_index": index,

            "score": float(score)
        }

        for index, score in zip(
            candidate_indices,
            scores
        )
    ]

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return {

        "ranking": [
            item["chunk_index"]
            for item in ranked
        ],

        "scores": ranked,

        "reranking_seconds": elapsed,

        "max_pair_tokens": max(token_lengths),

        "potentially_truncated_chunks": truncated_indices
    }


# ============================================================
# TABLE-AWARE EVIDENCE SELECTION
# ============================================================

def expand_table_evidence(
    ranking,
    tables,
    chunk_to_table
):
    """
    When a table fragment is selected, insert its related
    original fragments in document order.

    Each fragment consumes one position in the ranking.
    Duplicate chunks are removed.
    """

    expanded = []

    seen = set()

    for index in ranking:

        table_id = chunk_to_table.get(index)

        if table_id is None:

            members = [index]

        else:

            members = tables[
                table_id
            ]["chunk_indices"]

        for member in members:

            if member not in seen:

                expanded.append(member)

                seen.add(member)

    return expanded


# ============================================================
# EVIDENCE COVERAGE
# ============================================================

def calculate_table_coverage(
    question_id,
    retrieved
):
    """
    Diagnostic coverage for questions with known
    fragmented table evidence.

    These labels are used only for evaluation.
    They do not influence retrieval or reranking.
    """

    required_evidence = {

        "Q04": {71, 72},

        "Q36": {71, 72},

        "Q72": {130, 131, 132}
    }

    if question_id not in required_evidence:
        return None

    required = required_evidence[question_id]

    retrieved_set = set(retrieved[:FINAL_K])

    return {

        "required_chunks": sorted(required),

        "retrieved_evidence": sorted(
            retrieved_set.intersection(required)
        ),

        "coverage": (
            len(retrieved_set.intersection(required))
            / len(required)
        ),

        "complete": required.issubset(retrieved_set)
    }


# ============================================================
# QUESTION EVALUATION
# ============================================================

def evaluate_question(
    item,
    candidate_indices,
    prepared_texts,
    tables,
    chunk_to_table,
    reranker,
    token_limit
):

    question_id = item["id"]

    question = item["question"]

    relevant = set(
        item["relevant_chunks"]
    )

    results = {}

    for name in CONFIGURATIONS:

        reranking = rerank(

            question,

            candidate_indices,

            prepared_texts[name],

            reranker,

            token_limit
        )

        original_ranking = reranking["ranking"]

        expansion_seconds = 0.0
        if name in {"D - Table reconstruction", STRATEGY_E}:
            # Expand only after scoring. Each fragment uses one top-k slot.
            expansion_start = time.perf_counter()

            final_ranking = expand_table_evidence(

                original_ranking,

                tables,

                chunk_to_table
            )

            expansion_seconds = time.perf_counter() - expansion_start
        else:
            final_ranking = original_ranking

        metrics = calculate_metrics(

            final_ranking,

            relevant
        )

        relevant_ranks = {

            str(index): rank

            for rank, index in enumerate(
                final_ranking,
                start=1
            )

            if index in relevant
        }

        table_coverage = calculate_table_coverage(

            question_id,

            final_ranking
        )

        results[name] = {

            "metrics": metrics,

            "relevant_ranks": relevant_ranks,

            "raw_reranked_top_10": (
                original_ranking[:METRIC_K]
            ),

            "retrieved_chunks": (
                final_ranking[:METRIC_K]
            ),

            "production_top_5": (
                final_ranking[:FINAL_K]
            ),

            "additional_top5_chunks": [

                index

                for index in final_ranking[:FINAL_K]

                if index not in candidate_indices
            ],

            "table_evidence": table_coverage,

            "expansion_seconds": expansion_seconds,
            "predict_plus_expansion_seconds": (
                reranking["reranking_seconds"] + expansion_seconds
            ),
            "reranking_seconds": (
                reranking["reranking_seconds"]
            ),

            "max_pair_tokens": (
                reranking["max_pair_tokens"]
            ),

            "potentially_truncated_chunks": (
                reranking["potentially_truncated_chunks"]
            )
        }

        print(
            f"{name:<32}"
            f"R@5: {metrics['recall@5']:.4f}  "
            f"MRR: {metrics['mrr@10']:.4f}  "
            f"Ranks: {relevant_ranks}"
        )

    return {

        "id": question_id,

        "question": question,

        "relevant_chunks": sorted(relevant),

        "candidate_indices": candidate_indices,

        "configurations": results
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

            "metrics": metrics,

            "mean_expansion_seconds": average([
                result["expansion_seconds"] for result in results
            ]),
            "mean_predict_plus_expansion_seconds": average([
                result["predict_plus_expansion_seconds"] for result in results
            ]),
            "mean_reranking_seconds": average([

                result["reranking_seconds"]

                for result in results
            ]),

            "max_pair_tokens": max(

                result["max_pair_tokens"]

                for result in results
            ),

            "potentially_truncated_pairs": sum(

                len(
                    result["potentially_truncated_chunks"]
                )

                for result in results
            )
        }

    return aggregate


def print_metric_table(title, details, aggregate):

    print("\n" + "=" * 105)

    print(f"{title} ({len(details)} questions)")

    print("=" * 105)

    print(
        f"\n{'Configuration':<33}"
        f"{'P@5':<12}"
        f"{'R@5':<12}"
        f"{'R@10':<12}"
        f"{'MRR@10':<12}"
        f"{'Predict(s)':<12}"
        f"{'Expand(ms)':<12}"
        f"{'Sum(s)':<12}"
    )

    print("-" * 117)

    for name, result in aggregate.items():

        metrics = result["metrics"]

        print(
            f"{name:<33}"
            f"{metrics['precision@5']:<12.4f}"
            f"{metrics['recall@5']:<12.4f}"
            f"{metrics['recall@10']:<12.4f}"
            f"{metrics['mrr@10']:<12.4f}"
            f"{result['mean_reranking_seconds']:<12.4f}"
            f"{1000 * result['mean_expansion_seconds']:<12.4f}"
            f"{result['mean_predict_plus_expansion_seconds']:<12.4f}"
        )


# ============================================================
# QUESTION-LEVEL IMPACT
# ============================================================

def analyze_impact(details):

    impact = {}

    baseline_name = "A - Baseline"

    for name in CONFIGURATIONS:

        if name == baseline_name:
            continue

        impact[name] = {}

        for metric in METRIC_NAMES:

            improved = []

            degraded = []

            unchanged = []

            for item in details:

                baseline = item[
                    "configurations"
                ][baseline_name]["metrics"][metric]

                current = item[
                    "configurations"
                ][name]["metrics"][metric]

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
# TARGETED DIAGNOSTICS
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

        print(
            "Relevant chunks:",
            item["relevant_chunks"]
        )

        for name, result in item["configurations"].items():

            print(f"\n{name}")

            print(
                "Relevant ranks:",
                result["relevant_ranks"]
            )

            print(
                "Top 5:",
                result["production_top_5"]
            )

            print(
                "Additional evidence outside candidate pool:",
                result["additional_top5_chunks"]
            )

            if result["table_evidence"] is not None:

                evidence = result["table_evidence"]

                print(
                    f"Table coverage: "
                    f"{evidence['coverage']:.4f}"
                )

                print(
                    "Complete table evidence:",
                    evidence["complete"]
                )


# ============================================================
# BASELINE VERIFICATION
# ============================================================

def verify_baseline(details):

    if not CONTEXT_RESULTS_PATH.exists():

        return {
            "status": "Previous results unavailable"
        }

    previous = load_json(CONTEXT_RESULTS_PATH)

    previous_lookup = {

        item["id"]: item

        for item in previous["details"]
    }

    mismatches = []

    for item in details:

        question_id = item["id"]

        old = previous_lookup.get(question_id)

        if (
            old is None
            or old["question"] != item["question"]
            or sorted(old["relevant_chunks"])
            != item["relevant_chunks"]
        ):

            return {
                "status": "Dataset mismatch"
            }

        old_metrics = old[
            "configurations"
        ]["B - Reranker enrichment"]["metrics"]

        new_metrics = item[
            "configurations"
        ]["A - Baseline"]["metrics"]

        if any(

            abs(old_metrics[metric] - new_metrics[metric])
            > 1e-9

            for metric in METRIC_NAMES
        ):

            mismatches.append(question_id)

    return {

        "status": (
            "Matched" if not mismatches else "Different"
        ),

        "changed_questions": mismatches
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("\n" + "=" * 90)

    print("DOCUMIND TABLE-AWARE RETRIEVAL EXPERIMENT")

    print("=" * 90)

    chunks, questions, candidate_lookup = (
        load_experiment_data()
    )

    context_index = build_context_index(chunks)

    baseline_texts = build_baseline_texts(

        chunks,

        context_index
    )

    tables, chunk_to_table = build_table_index(
        chunks
    )

    display_tables(tables)

    prepared_texts = prepare_configuration_texts(

        chunks,

        baseline_texts,

        tables,

        chunk_to_table
    )

    # --------------------------------------------------------
    # LOAD CROSS-ENCODER
    # --------------------------------------------------------

    print("\nLoading cross-encoder...")

    reranker = CrossEncoder(
        RERANKER_NAME
    )

    reranker.predict([
        [
            "Warm-up question.",
            "Warm-up document."
        ]
    ])

    token_limit = get_reranker_limit(
        reranker
    )

    print("Cross-encoder token limit:", token_limit)

    # --------------------------------------------------------
    # EVALUATION LOOP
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

            candidate_lookup[item["id"]],

            prepared_texts,

            tables,

            chunk_to_table,

            reranker,

            token_limit
        )

        detailed_results.append(result)

    # --------------------------------------------------------
    # GROUP-WISE METRICS
    # --------------------------------------------------------

    groups = {

        "overall": detailed_results,

        "single_chunk": [

            item for item in detailed_results
            if len(item["relevant_chunks"]) == 1
        ],

        "multi_chunk": [

            item for item in detailed_results
            if len(item["relevant_chunks"]) > 1
        ],

        "table_questions": [

            item for item in detailed_results
            if item["id"] in {"Q04", "Q36", "Q72"}
        ]
    }

    group_results = {}

    for name, group in groups.items():

        if not group:
            continue

        aggregate = aggregate_results(group)

        print_metric_table(

            name.replace("_", " ").upper(),

            group,

            aggregate
        )

        group_results[name] = {

            "question_count": len(group),

            "results": aggregate
        }

    # --------------------------------------------------------
    # TOKEN LENGTH ANALYSIS
    # --------------------------------------------------------

    print("\n========== TOKEN LENGTH ANALYSIS ==========")

    overall = group_results["overall"]["results"]

    for name, result in overall.items():

        print(f"\n{name}")

        print(
            "Maximum pair tokens:",
            result["max_pair_tokens"]
        )

        print(
            "Potentially truncated pairs:",
            result["potentially_truncated_pairs"]
        )

    # --------------------------------------------------------
    # QUESTION IMPACT
    # --------------------------------------------------------

    impact = analyze_impact(detailed_results)

    print_impact(impact)
    # Repeated model predictions can occasionally break close ties differently.
    mismatches = [
        row["id"] for row in detailed_results
        if row["configurations"]["C - Table header enrichment"]["raw_reranked_top_10"]
        != row["configurations"][STRATEGY_E]["raw_reranked_top_10"]
    ]
    print("C/E raw top-10 mismatches before expansion:", mismatches)

    print_diagnostics(detailed_results)

    # --------------------------------------------------------
    # BASELINE VERIFICATION
    # --------------------------------------------------------

    baseline_check = verify_baseline(
        detailed_results
    )

    print("\n========== BASELINE VERIFICATION ==========")

    print("Status:", baseline_check["status"])

    print(
        "Changed questions:",
        baseline_check.get("changed_questions", [])
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    table_summary = {

        table_id: {

            "table_number": table["table_number"],

            "title": table["title"],

            "header": table["header"],

            "chunk_indices": table["chunk_indices"]
        }

        for table_id, table in tables.items()
    }

    output = {

        "configuration": {

            "total_questions": len(questions),

            "candidate_depth": CANDIDATE_K,

            "final_k": FINAL_K,

            "metric_k": METRIC_K,

            "reranker": RERANKER_NAME,

            "reranker_token_limit": token_limit,

            "adjacent_words": ADJACENT_WORDS,

            "max_table_chunks": MAX_TABLE_CHUNKS,

            "gemini_requests": 0
        },

        "detected_tables": table_summary,

        "group_results": group_results,

        "question_impact": impact,
        "c_e_raw_top10_mismatches": mismatches,

        "baseline_verification": baseline_check,

        "details": detailed_results
    }

    save_json(
        OUTPUT_PATH,
        output
    )

    print("\n" + "=" * 90)

    print("TABLE-AWARE RETRIEVAL EXPERIMENT COMPLETED")

    print("=" * 90)

    print("Results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
