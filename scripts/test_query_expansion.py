
from src.query_expansion import expand_query
from src.embeddings import load_embedding_model, generate_embeddings
from src.hybrid_retriever import hybrid_retrieve
from sentence_transformers import CrossEncoder
from main import build_chunks

# Load document and models
model = load_embedding_model()
pages, chunks = build_chunks(model)
embeddings = generate_embeddings(chunks, model)

# Original question
query = "What factors were used for landslide susceptibility mapping?"

# Generate alternative queries
queries = expand_query(query)

print("\n========== GENERATED QUERIES ==========")
for q in queries:
    print("-", q)

# Retrieve candidates from every query
candidate_dict = {}

for q in queries:
    results = hybrid_retrieve(
        q,
        chunks,
        embeddings,
        model,
        top_k=75
    )

    for result in results:
        idx = result["chunk_index"]
        candidate_dict[idx] = result

candidates = list(candidate_dict.values())

from evaluation.legacy_metrics import ground_truth
relevant = set(ground_truth[query])

candidate_indices = {
    result["chunk_index"] for result in candidates
}

found = candidate_indices & relevant

print("\n========== CANDIDATE RECALL ==========")
print(f"Relevant candidates: {len(found)}/{len(relevant)}")
print("Found:", sorted(found))
print("Missing:", sorted(relevant - candidate_indices))
print("\nTotal unique candidates:", len(candidates))

# Rerank combined candidates
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

rerank_query = (
    "Identify the landslide conditioning factors or input variables "
    "used in landslide susceptibility mapping. "
    "Find passages that list or describe these factors."
)

pairs = [
    (rerank_query, result["text"])
    for result in candidates
]

scores = reranker.predict(pairs)

ranked = sorted(
    zip(candidates, scores),
    key=lambda x: x[1],
    reverse=True
)

print("\n========== FINAL RERANKED RESULTS ==========")

for result, score in ranked[:10]:
    print(
        f"\nChunk {result['chunk_index']} | "
        f"Score: {score:.4f} | "
        f"Pages: {result['pages']}"
    )
    print(result["text"][:400])

from evaluation.legacy_metrics import ground_truth
relevant = set(ground_truth[query])

retrieved_top5 = {
    result["chunk_index"]
    for result, score in ranked[:5]
}

retrieved_top10 = {
    result["chunk_index"]
    for result, score in ranked[:10]
}

print("\n========== RETRIEVAL EVALUATION ==========")

for k, retrieved in [(5, retrieved_top5), (10, retrieved_top10)]:
    found = retrieved & relevant

    print(f"\nRecall@{k}: {len(found)}/{len(relevant)}")
    print("Relevant chunks:", sorted(found))