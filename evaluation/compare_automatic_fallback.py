
import json
import os
import pickle
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors
from sentence_transformers import CrossEncoder

from src.embeddings import load_embedding_model
from src.hybrid_retriever import hybrid_retrieve
from src.query_expansion import expand_query


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "evaluation" / "dataset.json"
DOCUMENTS_DIR = BASE_DIR / "data" / "processed" / "documents"

OUTPUT_PATH = (
    BASE_DIR / "evaluation" / "automatic_fallback_comparison.json"
)

CACHE_PATH = (
    BASE_DIR / "evaluation" / "automatic_fallback_cache.json"
)

DOCUMENT_FILENAME = "Sample.pdf"

CANDIDATE_K = 75
METRIC_K = 10
FINAL_K = 5

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"

GEMINI_REQUEST_INTERVAL = 4.5

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

last_gemini_request = 0.0


# ============================================================
# GEMINI REQUEST PACING
# ============================================================

def wait_for_gemini():
    global last_gemini_request

    elapsed = time.monotonic() - last_gemini_request
    remaining = GEMINI_REQUEST_INTERVAL - elapsed

    if remaining > 0:
        time.sleep(remaining)


def mark_gemini_request():
    global last_gemini_request
    last_gemini_request = time.monotonic()


# ============================================================
# CACHE
# ============================================================

def load_cache():
    if CACHE_PATH.exists():
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as file:
                return json.load(file)
        except Exception:
            print("Cache could not be loaded. Creating new cache.")

    return {
        "expanded_queries": {},
        "fallback_questions": {}
    }


cache = load_cache()


def save_cache():
    with open(CACHE_PATH, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=4, ensure_ascii=False)


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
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
            f"{DOCUMENT_FILENAME} not found in {DOCUMENTS_DIR}"
        )

    document = max(
        matching_documents,
        key=lambda item: len(item.get("chunks", []))
    )

    print("Loaded:", document["filename"])
    print("Total chunks:", len(document["chunks"]))

    return document


# ============================================================
# QUERY EXPANSION WITH CACHE
# ============================================================

def get_expanded_queries(question):

    if question in cache["expanded_queries"]:
        return cache["expanded_queries"][question]

    wait_for_gemini()
    mark_gemini_request()

    queries = expand_query(question)

    if not queries:
        queries = [question]

    unique_queries = []
    seen = set()

    for query in [question] + queries:

        cleaned = query.strip()

        if cleaned and cleaned.casefold() not in seen:
            unique_queries.append(cleaned)
            seen.add(cleaned.casefold())

    cache["expanded_queries"][question] = unique_queries
    save_cache()

    return unique_queries


# ============================================================
# TARGETED FALLBACK QUESTION GENERATION
# ============================================================

def generate_fallback_question(question):

    if question in cache["fallback_questions"]:
        return cache["fallback_questions"][question]

    prompt = f"""
You are a query reformulation system for document retrieval.

Rewrite the original question into ONE answer-focused
retrieval query.

Requirements:
1. Preserve the exact meaning and intent.
2. Identify the specific information expected in the answer.
3. Make important technical terms explicit.
4. Do not introduce new facts or assumptions.
5. Do not broaden or narrow the question.
6. Do not answer the question.
7. Return only the reformulated question.

Original question:
{question}
"""

    for attempt in range(3):

        try:
            wait_for_gemini()
            mark_gemini_request()

            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )

            if not response.text:
                raise ValueError("Empty reformulation response.")

            fallback = response.text.strip()
            fallback = fallback.strip('"').strip("'")

            fallback = re.sub(
                r"^\s*(?:fallback question|reformulated question)\s*:\s*",
                "",
                fallback,
                flags=re.IGNORECASE
            )

            fallback = re.sub(
                r"^\s*\d+[\.\)]\s*",
                "",
                fallback
            ).strip()

            if not fallback:
                raise ValueError("Invalid reformulation.")

            cache["fallback_questions"][question] = fallback
            save_cache()

            return fallback

        except errors.ServerError as error:

            print("Gemini server error:", error)

            if attempt < 2:
                time.sleep(2 ** attempt)

        except errors.ClientError as error:

            error_text = str(error)

            if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:

                wait_seconds = 60

                match = re.search(
                    r"retry in ([\d.]+)s",
                    error_text,
                    re.IGNORECASE
                )

                if match:
                    wait_seconds = float(match.group(1)) + 2

                print(
                    f"Gemini rate limit reached. "
                    f"Waiting {wait_seconds:.1f} seconds."
                )

                time.sleep(wait_seconds)

                if attempt < 2:
                    continue

            print("Reformulation failed:", error)
            break

        except Exception as error:

            print("Reformulation failed:", error)
            break

    # Preserve the original question if generation fails.
    cache["fallback_questions"][question] = question
    save_cache()

    return question


# ============================================================
# PRODUCTION-EQUIVALENT CANDIDATE RETRIEVAL
# ============================================================

def retrieve_candidates(question, document, embedding_model):

    expanded_queries = get_expanded_queries(question)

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

                enriched_result = result.copy()
                enriched_result["retrieval_evidence"] = []

                candidates[chunk_index] = enriched_result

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
# METRICS
# ============================================================

def get_relevant_ranks(ranked, relevant_chunks):

    relevant_set = {str(index) for index in relevant_chunks}

    ranks = {}

    for rank, candidate in enumerate(ranked, start=1):

        chunk_index = str(candidate["chunk_index"])

        if chunk_index in relevant_set:
            ranks[chunk_index] = rank

    return ranks


def calculate_question_metrics(ranked, relevant_chunks):

    relevant_set = {str(index) for index in relevant_chunks}

    ranks = get_relevant_ranks(ranked, relevant_chunks)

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

    first_relevant_rank = min(ranks.values()) if ranks else None

    reciprocal_rank = (
        1 / first_relevant_rank
        if first_relevant_rank is not None
        and first_relevant_rank <= METRIC_K
        else 0.0
    )

    return {
        "precision_at_5": precision5,
        "recall_at_5": recall5,
        "recall_at_10": recall10,
        "mrr_at_10": reciprocal_rank,
        "relevant_ranks": ranks
    }


def calculate_aggregate_metrics(results):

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
# MAIN EXPERIMENT
# ============================================================

def main():

    dataset = load_dataset()
    questions = dataset["questions"]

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
        "Original": [],
        "Always fallback": [],
        "Selective fallback": []
    }

    detailed_results = []

    fallback_generated_count = 0
    fallback_selected_count = 0

    reformulation_times = []

    for position, item in enumerate(questions, start=1):

        question_id = item["id"]
        question = item["question"]
        relevant_chunks = item["relevant_chunks"]

        print("\n" + "=" * 70)
        print(f"{position}/{len(questions)} | {question_id}: {question}")
        print("=" * 70)

        # ----------------------------------------------------
        # 1. Shared production-equivalent candidate pool
        # ----------------------------------------------------

        candidates = retrieve_candidates(
            question,
            document,
            embedding_model
        )

        candidate_indices = {
            str(candidate["chunk_index"])
            for candidate in candidates
        }

        relevant_set = {str(index) for index in relevant_chunks}

        candidate_recall = (
            len(candidate_indices.intersection(relevant_set))
            / len(relevant_set)
            if relevant_set else 0.0
        )

        print("Candidate pool:", len(candidates))
        print(f"Candidate recall: {candidate_recall:.4f}")

        # ----------------------------------------------------
        # 2. Original reranking
        # ----------------------------------------------------

        original_ranking = rerank_candidates(
            question,
            candidates,
            reranker
        )

        # ----------------------------------------------------
        # 3. Targeted reformulation
        # ----------------------------------------------------

        start = time.perf_counter()

        fallback_question = generate_fallback_question(question)

        reformulation_time = time.perf_counter() - start

        reformulation_times.append(reformulation_time)

        if fallback_question != question:
            fallback_generated_count += 1

        print("Fallback question:", fallback_question)

        # ----------------------------------------------------
        # 4. Fallback reranking
        # ----------------------------------------------------

        fallback_ranking = rerank_candidates(
            fallback_question,
            candidates,
            reranker
        )

        # ----------------------------------------------------
        # 5. Selective fallback decision
        # ----------------------------------------------------

        original_top_score = (
            original_ranking[0]["rerank_score"]
            if original_ranking else float("-inf")
        )

        fallback_top_score = (
            fallback_ranking[0]["rerank_score"]
            if fallback_ranking else float("-inf")
        )

        if fallback_top_score > original_top_score:

            selected_ranking = fallback_ranking
            decision = "fallback"

            fallback_selected_count += 1

        else:

            selected_ranking = original_ranking
            decision = "original"

        # ----------------------------------------------------
        # 6. Calculate metrics
        # ----------------------------------------------------

        original_metrics = calculate_question_metrics(
            original_ranking,
            relevant_chunks
        )

        fallback_metrics = calculate_question_metrics(
            fallback_ranking,
            relevant_chunks
        )

        selected_metrics = calculate_question_metrics(
            selected_ranking,
            relevant_chunks
        )

        strategies["Original"].append(original_metrics)
        strategies["Always fallback"].append(fallback_metrics)
        strategies["Selective fallback"].append(selected_metrics)

        # ----------------------------------------------------
        # 7. Display relevant ranks
        # ----------------------------------------------------

        print(
            "Original relevant ranks:",
            original_metrics["relevant_ranks"]
        )

        print(
            "Fallback relevant ranks:",
            fallback_metrics["relevant_ranks"]
        )

        print(
            "Selected relevant ranks:",
            selected_metrics["relevant_ranks"]
        )

        print("Decision:", decision)

        print("Original MRR:", round(original_metrics["mrr_at_10"], 4))
        print("Fallback MRR:", round(fallback_metrics["mrr_at_10"], 4))
        print("Selected MRR:", round(selected_metrics["mrr_at_10"], 4))

        # ----------------------------------------------------
        # 8. Save individual question results
        # ----------------------------------------------------

        detailed_results.append({
            "question_id": question_id,
            "question": question,
            "fallback_question": fallback_question,
            "candidate_pool_size": len(candidates),
            "candidate_recall": candidate_recall,
            "decision": decision,
            "original": original_metrics,
            "always_fallback": fallback_metrics,
            "selective_fallback": selected_metrics,
            "reformulation_time": reformulation_time
        })

        # Persist cache after each question.
        save_cache()

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    aggregate_results = {
        strategy: calculate_aggregate_metrics(results)
        for strategy, results in strategies.items()
    }

    print("\n" + "=" * 100)
    print("FINAL AUTOMATIC FALLBACK COMPARISON")
    print("=" * 100)

    print(
        f"\n{'Strategy':<23}"
        f"{'P@5':<12}"
        f"{'R@5':<12}"
        f"{'R@10':<12}"
        f"{'MRR@10':<12}"
    )

    print("-" * 70)

    for strategy, metrics in aggregate_results.items():

        print(
            f"{strategy:<23}"
            f"{metrics['precision_at_5']:<12.4f}"
            f"{metrics['recall_at_5']:<12.4f}"
            f"{metrics['recall_at_10']:<12.4f}"
            f"{metrics['mrr_at_10']:<12.4f}"
        )

    average_reformulation_time = (
        sum(reformulation_times) / len(reformulation_times)
        if reformulation_times else 0.0
    )

    print("\nFallback questions generated:", fallback_generated_count)
    print("Fallback selected:", fallback_selected_count)
    print("Total questions:", len(questions))

    print(
        "Average reformulation time:",
        f"{average_reformulation_time:.3f} seconds"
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
            "gemini_model": GEMINI_MODEL,
            "retrieval": "production_equivalent_multi_query_rrf"
        },
        "aggregate_results": aggregate_results,
        "fallback_generated_count": fallback_generated_count,
        "fallback_selected_count": fallback_selected_count,
        "average_reformulation_time": average_reformulation_time,
        "details": detailed_results
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
