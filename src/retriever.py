
import numpy as np


def retrieve_relevant_chunks(query, chunks, embeddings, model, top_k=5):

    # Convert embeddings to NumPy array
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Step 1: Generate query embedding
    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    ).astype(np.float32)

    # Step 2: Normalize query embedding
    query_norm = np.linalg.norm(query_embedding)
    query_embedding = query_embedding / (query_norm + 1e-10)

    # Step 3: Normalize document embeddings
    embedding_norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    normalized_embeddings = embeddings / (
        embedding_norms + 1e-10
    )

    # Step 4: Calculate cosine similarities
    similarities = np.dot(
        normalized_embeddings,
        query_embedding
    )

    # Step 5: Get top-k matching indices
    top_k = min(top_k, len(chunks))

    top_indices = np.argsort(similarities)[::-1][:top_k]

    # Step 6: Prepare results
    results = []

    for index in top_indices:

        results.append({
            "text": chunks[index]["text"],
            "pages": chunks[index]["pages"],
            "similarity": float(similarities[index])
        })

    return results
