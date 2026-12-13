
import argparse
import sys
import numpy as np

from sentence_transformers import CrossEncoder

from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import chunk_pages
from src.embeddings import load_embedding_model, generate_embeddings
from src.hybrid_retriever import hybrid_retrieve

from evaluation import (
    ground_truth,
    precision_at_k,
    recall_at_k,
    reciprocal_rank
)


# ==========================================
# Configuration
# ==========================================

PDF_PATH = "data/documents/sample.pdf"

CHUNK_SIZE = 200
CHUNK_OVERLAP = 40

BASELINE_TOP_K = 5
RERANK_CANDIDATE_K = 50
FINAL_TOP_K = 5

DIAGNOSTIC_QUERY = (
    "Which machine learning algorithms were used in the project?"
)


# ==========================================
# Argument Parser
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--inspect-pages",
    type=str,
    help="Inspect chunks from selected PDF pages, e.g. 40-44"
)

args = parser.parse_args()


# ==========================================
# Step 1: Extract PDF Text
# ==========================================

print("\n========== PDF EXTRACTION ==========")

pages = extract_text_from_pdf(PDF_PATH)

print("Total pages extracted:", len(pages))


# ==========================================
# Step 2: Load Embedding Model
# ==========================================

print("\n========== LOADING EMBEDDING MODEL ==========")

model = load_embedding_model()


# ==========================================
# Step 3: Generate Chunks
# ==========================================

print("\n========== CHUNKING ==========")

chunks = chunk_pages(
    pages,
    tokenizer=model.tokenizer,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
)

print("Total chunks generated:", len(chunks))


# ==========================================
# Optional: Inspect Selected Pages
# ==========================================

if args.inspect_pages:

    start_page, end_page = map(
        int,
        args.inspect_pages.split("-")
    )

    print("\n========== PAGE INSPECTION ==========")

    for i, chunk in enumerate(chunks):

        if any(
            start_page <= page <= end_page
            for page in chunk["pages"]
        ):

            print(f"\n--- Chunk Index: {i} ---")
            print("Pages:", chunk["pages"])
            print("Text:", chunk["text"])

    print("\n=====================================")

    sys.exit(0)


# ==========================================
# Step 4: Inspect Chunk Distribution
# ==========================================

token_lengths = [
    len(
        model.tokenizer(
            chunk["text"],
            add_special_tokens=True,
            truncation=False
        )["input_ids"]
    )
    for chunk in chunks
]

print("\n========== CHUNK DISTRIBUTION ==========")

print("Total chunks:", len(chunks))
print("Shortest chunk:", min(token_lengths))
print("Longest chunk:", max(token_lengths))
print("Average chunk length:", round(np.mean(token_lengths), 2))

print(
    "Chunks below 50 tokens:",
    sum(x < 50 for x in token_lengths)
)

print(
    "Chunks between 50-100:",
    sum(50 <= x < 100 for x in token_lengths)
)

print(
    "Chunks between 100-200:",
    sum(100 <= x <= 200 for x in token_lengths)
)

print(
    "Chunks exceeding model limit:",
    sum(x > model.max_seq_length for x in token_lengths)
)

print("========================================")


# ==========================================
# Step 5: Generate Embeddings
# ==========================================

print("\n========== GENERATING EMBEDDINGS ==========")

embeddings = generate_embeddings(chunks, model)

print("Embedding shape:", embeddings.shape)


# ==========================================
# Step 6: Baseline Hybrid Retrieval
# ==========================================

print("\n========== BASELINE HYBRID EVALUATION ==========")

baseline_metrics = {
    "precision": [],
    "recall": [],
    "mrr": []
}

for query, relevant_indices in ground_truth.items():

    print("\n--------------------------------------------")
    print("QUERY:", query)
    print("--------------------------------------------")

    results = hybrid_retrieve(
        query,
        chunks,
        embeddings,
        model,
        top_k=BASELINE_TOP_K
    )

    retrieved_indices = [
        result["chunk_index"]
        for result in results
    ]

    precision = precision_at_k(
        retrieved_indices,
        relevant_indices,
        k=FINAL_TOP_K
    )

    recall = recall_at_k(
        retrieved_indices,
        relevant_indices,
        k=FINAL_TOP_K
    )

    mrr = reciprocal_rank(
        retrieved_indices,
        relevant_indices,
        k=FINAL_TOP_K
    )

    baseline_metrics["precision"].append(precision)
    baseline_metrics["recall"].append(recall)
    baseline_metrics["mrr"].append(mrr)

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print("Chunk:", result["chunk_index"])
        print("Pages:", result["pages"])
        print("RRF score:", round(result["rrf_score"], 5))
        print("Text:", result["text"][:250])

    print("\nPrecision@5:", round(precision, 4))
    print("Recall@5:", round(recall, 4))
    print("MRR:", round(mrr, 4))


# ==========================================
# Step 7: Load Cross-Encoder
# ==========================================

print("\n========== LOADING CROSS-ENCODER ==========")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# ==========================================
# Step 8: Cross-Encoder Reranking
# ==========================================

print("\n========== CROSS-ENCODER RERANKING ==========")

reranked_metrics = {
    "precision": [],
    "recall": [],
    "mrr": []
}

for query, relevant_indices in ground_truth.items():

    print("\n--------------------------------------------")
    print("QUERY:", query)
    print("--------------------------------------------")

    # Retrieve the full hybrid ranking for diagnosis
    all_candidates = hybrid_retrieve(
        query,
        chunks,
        embeddings,
        model,
        top_k=len(chunks),
        diagnostics=(query == DIAGNOSTIC_QUERY),
        diagnostic_indices=(
        relevant_indices
        if query == DIAGNOSTIC_QUERY
        else None
        )
    )

    # Diagnose relevant chunk positions for the first query
    if query == DIAGNOSTIC_QUERY:

        print("\n--- Relevant Chunk Ranking ---")

        for target in relevant_indices:

            rank = next(
                (
                    i + 1
                    for i, candidate in enumerate(all_candidates)
                    if candidate["chunk_index"] == target
                ),
                None
            )

            print(f"Chunk {target}: Rank {rank}")

    # Restrict candidates to the top 20
    candidates = all_candidates[:RERANK_CANDIDATE_K]

    # Inspect the candidate pool for the diagnostic query
    if query == DIAGNOSTIC_QUERY:

        candidate_indices = [
            candidate["chunk_index"]
            for candidate in candidates
        ]

        print("\n--- Hybrid Candidate Inspection ---")

        print("Candidate chunk indices:", candidate_indices)

        relevant_candidates = [
            index
            for index in candidate_indices
            if index in relevant_indices
        ]

        print(
            "Relevant chunks found in candidate pool:",
            relevant_candidates
        )

        print(
            "Relevant chunks missing from candidate pool:",
            [
                index
                for index in relevant_indices
                if index not in candidate_indices
            ]
        )

    # Create query-document pairs
    pairs = [
        [query, candidate["text"]]
        for candidate in candidates
    ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # Attach scores and sort
    ranked_candidates = sorted(
        zip(candidates, scores),
        key=lambda item: item[1],
        reverse=True
    )

    # Select final top 5
    final_results = ranked_candidates[:FINAL_TOP_K]

    retrieved_indices = [
        result["chunk_index"]
        for result, score in final_results
    ]

    # Evaluate reranked results
    precision = precision_at_k(
        retrieved_indices,
        relevant_indices,
        k=FINAL_TOP_K
    )

    recall = recall_at_k(
        retrieved_indices,
        relevant_indices,
        k=FINAL_TOP_K
    )

    mrr = reciprocal_rank(
        retrieved_indices,
        relevant_indices,
        k=FINAL_TOP_K
    )

    reranked_metrics["precision"].append(precision)
    reranked_metrics["recall"].append(recall)
    reranked_metrics["mrr"].append(mrr)

    # Display final ranking
    print("\n--- Reranked Top 5 ---")

    for rank, (result, score) in enumerate(final_results, start=1):

        print(
            f"\nRank: {rank} | "
            f"Chunk: {result['chunk_index']} | "
            f"Pages: {result['pages']} | "
            f"Score: {float(score):.4f}"
        )

        print("Text:", result["text"][:250])

    print("\nPrecision@5:", round(precision, 4))
    print("Recall@5:", round(recall, 4))
    print("MRR:", round(mrr, 4))


# ==========================================
# Step 9: Final Comparison
# ==========================================

baseline_precision = np.mean(baseline_metrics["precision"])
baseline_recall = np.mean(baseline_metrics["recall"])
baseline_mrr = np.mean(baseline_metrics["mrr"])

reranked_precision = np.mean(reranked_metrics["precision"])
reranked_recall = np.mean(reranked_metrics["recall"])
reranked_mrr = np.mean(reranked_metrics["mrr"])

print("\n\n========== FINAL PERFORMANCE COMPARISON ==========")

print(
    f"{'Metric':<20}"
    f"{'Baseline':<15}"
    f"{'Reranked':<15}"
)

print("-" * 50)

print(
    f"{'Precision@5':<20}"
    f"{baseline_precision:<15.4f}"
    f"{reranked_precision:<15.4f}"
)

print(
    f"{'Recall@5':<20}"
    f"{baseline_recall:<15.4f}"
    f"{reranked_recall:<15.4f}"
)

print(
    f"{'MRR':<20}"
    f"{baseline_mrr:<15.4f}"
    f"{reranked_mrr:<15.4f}"
)

print("===================================================")
