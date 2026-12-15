
from main import build_chunks
from src.embeddings import load_embedding_model, generate_embeddings
from src.hybrid_retriever import hybrid_retrieve
from evaluation import ground_truth

model = load_embedding_model()
pages, chunks = build_chunks(model)
embeddings = generate_embeddings(chunks, model)

original_query = (
    "What factors were used for landslide susceptibility mapping?"
)

expanded_query = (
    "Landslide conditioning factors including elevation, slope, "
    "aspect, topographic wetness index, terrain ruggedness index, "
    "flow accumulation, distance to roads, distance to rivers, "
    "and land cover."
)

relevant = ground_truth[original_query]

for label, query in [
    ("ORIGINAL QUERY", original_query),
    ("EXPANDED QUERY", expanded_query)
]:
    results = hybrid_retrieve(
        query,
        chunks,
        embeddings,
        model,
        top_k=50
    )

    retrieved = [result["chunk_index"] for result in results]
    found = [idx for idx in relevant if idx in retrieved]

    print(f"\n========== {label} ==========")
    print("Relevant chunks retrieved:", len(found), "/", len(relevant))
    print("Retrieved relevant indices:", found)
    print("Top 10:", retrieved[:10])


results = hybrid_retrieve(
    expanded_query,
    chunks,
    embeddings,
    model,
    top_k=50
)

from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

pairs = [
    (expanded_query, result["text"])
    for result in results
]

scores = reranker.predict(pairs)

ranked = sorted(
    zip(results, scores),
    key=lambda x: x[1],
    reverse=True
)

print("\n========== EXPANDED QUERY: RERANKED TOP 10 ==========")

for result, score in ranked[:10]:
    print(
        f"Chunk {result['chunk_index']} | "
        f"Score: {score:.4f} | "
        f"Pages: {result['pages']}"
    )
