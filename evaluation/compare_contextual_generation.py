import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from google.genai import errors

from src.answer_generator import generate_answer


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "evaluation"

CHUNKS_PATH = (
    EVALUATION_DIR / "sample_chunks.json"
)

RETRIEVAL_RESULTS_PATH = (
    EVALUATION_DIR /
    "contextual_enrichment_comparison.json"
)

OUTPUT_PATH = (
    EVALUATION_DIR /
    "contextual_generation_comparison.json"
)

CACHE_PATH = (
    EVALUATION_DIR /
    "contextual_generation_cache.json"
)

GENERATOR_PATH = (
    BASE_DIR / "src" / "answer_generator.py"
)

QUESTION_IDS = [
    "Q14",
    "Q15",
    "Q16",
    "Q17",
    "Q18",
    "Q34",
    "Q36",
    "Q43",
    "Q72"
]

CONFIGURATIONS = {

    "A - Baseline": {

        "retrieval": "A - Baseline",

        "enriched_context": False
    },

    "B - Reranker enrichment": {

        "retrieval": "B - Reranker enrichment",

        "enriched_context": False
    },

    "C - Generation enrichment": {

        "retrieval": "B - Reranker enrichment",

        "enriched_context": True
    }
}

REQUEST_INTERVAL = 5.0

MAX_RETRIES = 3

last_request_time = 0.0


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="DocuMind contextual generation experiment"
    )

    parser.add_argument(
        "--questions",
        nargs="+",
        choices=QUESTION_IDS,
        default=QUESTION_IDS,
        help="Select individual evaluation questions."
    )

    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Regenerate answers for selected questions."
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

    with open(
        path,
        "r",
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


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
            allow_nan=False
        )

    os.replace(
        temporary_path,
        path
    )


# ============================================================
# GENERATION CACHE
# ============================================================

def load_cache():

    if CACHE_PATH.exists():

        return load_json(CACHE_PATH)

    return {}


def get_generator_fingerprint():

    return hashlib.sha256(
        GENERATOR_PATH.read_bytes()
    ).hexdigest()


def build_cache_key(
    question,
    chunks,
    generator_fingerprint
):

    payload = {

        "question": question,

        "generator_fingerprint": (
            generator_fingerprint
        ),

        "sources": [

            {

                "chunk_index": chunk["chunk_index"],

                "filename": chunk["filename"],

                "pages": chunk["pages"],

                "text": chunk["text"]
            }

            for chunk in chunks
        ]
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


# ============================================================
# LOAD EXPERIMENT DATA
# ============================================================

def load_experiment_data():

    chunks = load_json(CHUNKS_PATH)

    retrieval_results = load_json(
        RETRIEVAL_RESULTS_PATH
    )

    configuration = retrieval_results[
        "configuration"
    ]

    if configuration["candidate_depth"] != 40:

        raise ValueError(
            "Expected candidate depth 40."
        )

    if configuration["final_k"] != 5:

        raise ValueError(
            "Expected final retrieval depth 5."
        )

    if len(chunks) != retrieval_results[
        "enrichment_summary"
    ]["total_chunks"]:

        raise ValueError(
            "Chunk count does not match retrieval results."
        )

    chunk_lookup = {

        item["chunk_index"]: item

        for item in chunks
    }

    if len(chunk_lookup) != len(chunks):

        raise ValueError(
            "Duplicate chunk indices detected."
        )

    enrichment_lookup = {

        item["chunk_index"]: item

        for item in retrieval_results[
            "enrichment_details"
        ]
    }

    if set(chunk_lookup) != set(enrichment_lookup):

        raise ValueError(
            "Enrichment metadata does not match chunk indices."
        )

    question_lookup = {

        item["id"]: item

        for item in retrieval_results["details"]
    }

    document_name = configuration["document"]

    print("\n========== EXPERIMENT DATA ==========")

    print("Document:", document_name)

    print("Available chunks:", len(chunk_lookup))

    print(
        "Available questions:",
        len(question_lookup)
    )

    print(
        "Enriched chunks:",
        retrieval_results[
            "enrichment_summary"
        ]["enriched_chunks"]
    )

    print("Candidate depth:", configuration["candidate_depth"])

    print("Final retrieval depth:", configuration["final_k"])

    print("=====================================")

    return (
        chunk_lookup,
        enrichment_lookup,
        question_lookup,
        document_name
    )


# ============================================================
# RECONSTRUCT RETRIEVED CONTEXT
# ============================================================

def build_retrieved_chunks(
    indices,
    chunk_lookup,
    enrichment_lookup,
    document_name,
    enriched_context=False
):
    """
    Reconstruct original or enriched generation context
    using previously saved retrieval rankings.
    """

    retrieved_chunks = []

    for index in indices:

        if index not in chunk_lookup:

            raise ValueError(
                f"Missing source chunk: {index}"
            )

        original = chunk_lookup[index]

        metadata = enrichment_lookup[index]

        text = original["text"]

        parent_headings = metadata.get(
            "parent_headings",
            []
        )

        if enriched_context and parent_headings:

            prefix = "\n".join(
                parent_headings
            )

            text = prefix + "\n" + text

        retrieved_chunks.append({

            "chunk_index": index,

            "filename": document_name,

            "pages": original["pages"],

            "text": text,

            "parent_headings": (
                parent_headings
                if enriched_context else []
            )
        })

    return retrieved_chunks


# ============================================================
# GEMINI REQUEST PACING
# ============================================================

def wait_for_request():

    global last_request_time

    elapsed = (
        time.monotonic() - last_request_time
    )

    remaining = REQUEST_INTERVAL - elapsed

    if remaining > 0:

        time.sleep(remaining)

    last_request_time = time.monotonic()


# ============================================================
# GENERATE ANSWER WITH RETRY AND CACHE
# ============================================================

def generate_with_cache(
    question,
    chunks,
    cache,
    generator_fingerprint,
    fresh,
    generated_this_run,
    statistics
):

    cache_key = build_cache_key(
        question,
        chunks,
        generator_fingerprint
    )

    # Reuse cached answers when the question, generator
    # and complete context are identical.

    if cache_key in cache and (
        not fresh or cache_key in generated_this_run
    ):

        statistics["cache_hits"] += 1

        return {

            "answer": cache[cache_key]["answer"],

            "generation_seconds": None,

            "cache_hit": True
        }

    for attempt in range(MAX_RETRIES):

        try:

            wait_for_request()

            statistics["api_attempts"] += 1

            start = time.perf_counter()

            answer = generate_answer(
                question,
                chunks
            )

            elapsed = time.perf_counter() - start

            if not isinstance(answer, str) or not answer.strip():

                raise ValueError(
                    "Gemini returned an empty answer."
                )

            result = {

                "answer": answer.strip(),

                "generation_seconds": elapsed
            }

            cache[cache_key] = result

            generated_this_run.add(cache_key)

            save_json(
                CACHE_PATH,
                cache
            )

            statistics["generated_answers"] += 1

            return {

                **result,

                "cache_hit": False
            }

        except errors.ClientError as error:

            message = str(error)

            rate_limited = (
                getattr(error, "code", None) == 429
                or "RESOURCE_EXHAUSTED" in message
                or "429" in message
            )

            if not rate_limited:
                raise

            if attempt == MAX_RETRIES - 1:
                raise

            print(
                "Gemini rate limit reached. "
                "Waiting 60 seconds..."
            )

            time.sleep(60)

        except (errors.ServerError, ValueError):

            if attempt == MAX_RETRIES - 1:
                raise

            wait_seconds = 2 ** (attempt + 1)

            print(
                f"Generation failed. Retrying in "
                f"{wait_seconds} seconds..."
            )

            time.sleep(wait_seconds)

    raise RuntimeError(
        "Answer generation failed."
    )


# ============================================================
# SOURCE INFORMATION
# ============================================================

def build_source_summary(chunks):

    return [

        {

            "source_number": position,

            "chunk_index": chunk["chunk_index"],

            "pages": chunk["pages"],

            "parent_headings": chunk["parent_headings"]
        }

        for position, chunk in enumerate(
            chunks,
            start=1
        )
    ]


# ============================================================
# EVALUATE ONE QUESTION
# ============================================================

def evaluate_question(
    item,
    chunk_lookup,
    enrichment_lookup,
    document_name,
    cache,
    generator_fingerprint,
    fresh,
    generated_this_run,
    statistics
):

    question_id = item["id"]

    question = item["question"]

    relevant = set(item["relevant_chunks"])

    results = {}

    for name, config in CONFIGURATIONS.items():

        retrieval_name = config["retrieval"]

        enriched_context = config[
            "enriched_context"
        ]

        retrieval = item[
            "configurations"
        ][retrieval_name]

        indices = retrieval["production_top_5"]

        if len(indices) != 5:

            raise ValueError(
                f"Expected five retrieved chunks for "
                f"{question_id}, configuration {name}."
            )

        chunks = build_retrieved_chunks(

            indices,

            chunk_lookup,

            enrichment_lookup,

            document_name,

            enriched_context
        )

        print("\n" + "-" * 75)

        print(name)

        print("-" * 75)

        print("Retrieved chunks:", indices)

        print(
            "Relevant chunks retrieved:",
            sorted(relevant.intersection(indices))
        )

        print(
            "Enriched generation context:",
            enriched_context
        )

        print("\nSource mapping:")

        for position, chunk in enumerate(
            chunks,
            start=1
        ):

            print(
                f"Source {position}: "
                f"Chunk {chunk['chunk_index']} | "
                f"Pages {chunk['pages']} | "
                f"Parents {chunk['parent_headings']}"
            )

        generated = generate_with_cache(

            question,

            chunks,

            cache,

            generator_fingerprint,

            fresh,

            generated_this_run,

            statistics
        )

        print("\nGenerated answer:\n")

        print(generated["answer"])

        if generated["cache_hit"]:

            print("\nGeneration: CACHE HIT")

        else:

            print(
                f"\nGeneration time: "
                f"{generated['generation_seconds']:.3f}s"
            )

        results[name] = {

            "retrieval_configuration": retrieval_name,

            "enriched_generation_context": (
                enriched_context
            ),

            "retrieved_chunks": indices,

            "relevant_chunks_retrieved": sorted(
                relevant.intersection(indices)
            ),

            "sources": build_source_summary(chunks),

            "answer": generated["answer"],

            "generation_seconds": (
                generated["generation_seconds"]
            ),

            "cache_hit": generated["cache_hit"]
        }

    return {

        "id": question_id,

        "question": question,

        "relevant_chunks": sorted(relevant),

        "configurations": results
    }


# ============================================================
# GENERATION LATENCY SUMMARY
# ============================================================

def calculate_latency_summary(details):

    summary = {}

    for name in CONFIGURATIONS:

        values = [

            item["configurations"][name][
                "generation_seconds"
            ]

            for item in details

            if item["configurations"][name][
                "generation_seconds"
            ] is not None
        ]

        summary[name] = {

            "measured_requests": len(values),

            "mean_generation_seconds": (
                sum(values) / len(values)
                if values else None
            )
        }

    return summary


# ============================================================
# SAVE EXPERIMENT PROGRESS
# ============================================================

def save_results(
    details,
    statistics,
    generator_fingerprint,
    document_name,
    selected_questions
):

    output = {

        "configuration": {

            "document": document_name,

            "selected_questions": selected_questions,

            "completed_questions": len(details),

            "generator_fingerprint": (
                generator_fingerprint
            ),

            "candidate_depth": 40,

            "final_k": 5
        },

        "generation_statistics": statistics,

        "latency_summary": (
            calculate_latency_summary(details)
        ),

        "details": details
    }

    # Keep individual diagnostic runs separate from
    # the complete nine-question report.

    if selected_questions == QUESTION_IDS:

        output_path = OUTPUT_PATH

    else:

        suffix = "_".join(selected_questions)

        output_path = EVALUATION_DIR / (
            f"contextual_generation_{suffix}.json"
        )

    save_json(
        output_path,
        output
    )

    return output_path


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    args = parse_arguments()

    selected_questions = list(
        dict.fromkeys(args.questions)
    )

    print("\n" + "=" * 85)

    print("DOCUMIND CONTEXTUAL ANSWER GENERATION")

    print("=" * 85)

    (
        chunk_lookup,
        enrichment_lookup,
        question_lookup,
        document_name
    ) = load_experiment_data()

    cache = load_cache()

    generator_fingerprint = (
        get_generator_fingerprint()
    )

    generated_this_run = set()

    statistics = {

        "api_attempts": 0,

        "generated_answers": 0,

        "cache_hits": 0
    }

    print("\nSelected questions:", selected_questions)

    print(
        "Maximum unique generations before retries:",
        len(selected_questions) * len(CONFIGURATIONS)
    )

    detailed_results = []

    output_path = None

    try:

        for position, question_id in enumerate(
            selected_questions,
            start=1
        ):

            if question_id not in question_lookup:

                raise ValueError(
                    f"Question {question_id} not found."
                )

            item = question_lookup[question_id]

            print("\n" + "=" * 85)

            print(
                f"{position}/{len(selected_questions)} | "
                f"{question_id}: {item['question']}"
            )

            print("=" * 85)

            result = evaluate_question(

                item,

                chunk_lookup,

                enrichment_lookup,

                document_name,

                cache,

                generator_fingerprint,

                args.fresh,

                generated_this_run,

                statistics
            )

            detailed_results.append(result)

            output_path = save_results(

                detailed_results,

                statistics,

                generator_fingerprint,

                document_name,

                selected_questions
            )

            print(
                f"\nProgress saved: "
                f"{len(detailed_results)}/"
                f"{len(selected_questions)}"
            )

    except KeyboardInterrupt:

        print("\nExperiment interrupted.")

        print(
            "Generated answers have been cached. "
            "Run again to reuse them."
        )

        return

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 85)

    print("CONTEXTUAL GENERATION EXPERIMENT SUMMARY")

    print("=" * 85)

    print(
        "Questions evaluated:",
        len(detailed_results)
    )

    print(
        "Generation attempts:",
        statistics["api_attempts"]
    )

    print(
        "New answers generated:",
        statistics["generated_answers"]
    )

    print(
        "Cache hits:",
        statistics["cache_hits"]
    )

    latency_summary = calculate_latency_summary(
        detailed_results
    )

    print("\nAverage generation latency:")

    for name, result in latency_summary.items():

        mean = result["mean_generation_seconds"]

        if mean is None:

            print(f"{name}: N/A (cached)")

        else:

            print(
                f"{name}: {mean:.3f}s "
                f"({result['measured_requests']} requests)"
            )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()