
import argparse
import sys
import numpy as np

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


# Argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--inspect-pages", type=str)
args = parser.parse_args()


pdf_path = "data/documents/sample.pdf"


# Step 1: Extract PDF text
pages = extract_text_from_pdf(pdf_path)


# Step 2: Load embedding model
model = load_embedding_model()


# Step 3: Generate chunks
chunks = chunk_pages(
    pages,
    tokenizer=model.tokenizer,
    chunk_size=200,
    overlap=40
)


# Optional: Inspect selected pages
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


# Step 4: Inspect chunk distribution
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
print("Chunks below 50 tokens:", sum(x < 50 for x in token_lengths))
print("Chunks between 50-100:", sum(50 <= x < 100 for x in token_lengths))
print("Chunks between 100-200:", sum(100 <= x <= 200 for x in token_lengths))
print("========================================")


# Step 5: Inspect first 20 chunks
print("\n========== CHUNK INSPECTION ==========")

for i, chunk in enumerate(chunks[:20]):

    print(f"\n--- Chunk {i + 1} ---")
    print("Pages:", chunk["pages"])
    print("Tokens:", token_lengths[i])
    print("Text:", chunk["text"][:300])

print("\n======================================")


# Step 6: Generate embeddings
embeddings = generate_embeddings(chunks, model)

print("\n========== PIPELINE SUMMARY ==========")
print("Total pages:", len(pages))
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("Maximum chunk length:", max(token_lengths))
print("Chunks exceeding model limit:", sum(
    length > model.max_seq_length for length in token_lengths
))
print("======================================")


# Step 7: Retrieval Evaluation

queries = list(ground_truth.keys())

all_precision = []
all_recall = []
all_rr = []

for query in queries:

    print("\n\n============================================")
    print("QUERY:", query)
    print("============================================")

    results = hybrid_retrieve(
        query,
        chunks,
        embeddings,
        model,
        top_k=5
    )

    # Retrieved chunk indices
    retrieved_indices = [
        result["chunk_index"]
        for result in results
    ]

    # Ground-truth relevant chunk indices
    relevant_indices = ground_truth[query]

    # Calculate evaluation metrics
    precision = precision_at_k(
        retrieved_indices,
        relevant_indices
    )

    recall = recall_at_k(
        retrieved_indices,
        relevant_indices
    )

    rr = reciprocal_rank(
        retrieved_indices,
        relevant_indices
    )

    all_precision.append(precision)
    all_recall.append(recall)
    all_rr.append(rr)

    print("\n--- Evaluation Results ---")
    print("Precision@5:", round(precision, 4))
    print("Recall@5:", round(recall, 4))
    print("Reciprocal Rank:", round(rr, 4))

    # Display retrieved chunks
    for i, result in enumerate(results, 1):

        print(f"\n--- Result {i} ---")
        print("Chunk index:", result["chunk_index"])
        print("Pages:", result["pages"])
        print("RRF:", round(result["rrf_score"], 5))
        print("Text:", result["text"])


test_query = (
    "Which classification models and machine learning algorithms "
    "were implemented and compared? Random Forest (RF), "
    "Extreme Gradient Boosting (XGBoost), model training, "
    "prediction and performance evaluation."
)

expanded_results = hybrid_retrieve(
    test_query,
    chunks,
    embeddings,
    model,
    top_k=5
)

print("\n========== SECOND EXPANDED QUERY RESULTS ==========")

for rank, result in enumerate(expanded_results, 1):
    print(f"\nRank: {rank}")
    print("Chunk:", result["chunk_index"])
    print("Pages:", result["pages"])
    print("Text:", result["text"][:300])
# Step 8: Final Evaluation Summary

print("\n\n========== FINAL EVALUATION ==========")

print("Mean Precision@5:",
      round(np.mean(all_precision), 4))

print("Mean Recall@5:",
      round(np.mean(all_recall), 4))

print("Mean Reciprocal Rank (MRR):",
      round(np.mean(all_rr), 4))

print("======================================")


# Step 9: Short Chunk Inspection

print("\n========== SHORT CHUNK INSPECTION ==========")

for i, chunk in enumerate(chunks):

    if token_lengths[i] < 50:

        print(f"\n--- Chunk {i + 1} ---")
        print("Pages:", chunk["pages"])
        print("Tokens:", token_lengths[i])
        print("Text:", chunk["text"])

print("\n============================================")
