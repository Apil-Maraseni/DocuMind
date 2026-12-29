
from src.embeddings import load_embedding_model, generate_embeddings
from src.hybrid_retriever import hybrid_retrieve
from src.query_expansion import expand_query
from src.answer_generator import generate_answer
from sentence_transformers import CrossEncoder
from main import build_chunks

# 1. Load document and embedding model
model = load_embedding_model()
pages, chunks = build_chunks(model)
embeddings = generate_embeddings(chunks, model)

# 2. User question
query = "What factors were used for landslide susceptibility mapping?"

# 3. Expand query
queries = expand_query(query)

# 4. Retrieve candidates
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
        candidate_dict[result["chunk_index"]] = result

candidates = list(candidate_dict.values())

# 5. Rerank candidates
rerank_query = (
    "Identify the landslide conditioning factors or input variables "
    "used in landslide susceptibility mapping. "
    "Find passages that list or describe these factors."
)

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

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

retrieved_chunks = [
    result for result, score in ranked[:5]
]
print("\n========== SOURCES SENT TO GEMINI ==========")

for chunk in retrieved_chunks:
    print(
        f"\nChunk {chunk['chunk_index']} | "
        f"Pages: {chunk['pages']}"
    )
    print(chunk["text"])
# 6. Generate answer
answer = generate_answer(query, retrieved_chunks)

print("\n========== DOCUMIND ANSWER ==========")
print(answer)

