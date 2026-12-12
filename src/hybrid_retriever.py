
import numpy as np
import re
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def hybrid_retrieve(
    query,
    chunks,
    embeddings,
    model,
    top_k=5,
    rrf_k=60
):

    # 1. Tokenize document chunks
    tokenized_chunks = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    # 2. Initialize BM25
    bm25 = BM25Okapi(tokenized_chunks)

    # 3. Sparse retrieval (BM25)
    query_tokens = tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_ranking = np.argsort(
        bm25_scores
    )[::-1]

    # 4. Dense retrieval
    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    ).astype(np.float32)

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    query_embedding /= (
        np.linalg.norm(query_embedding) + 1e-10
    )

    normalized_embeddings = embeddings / (
        np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True
        ) + 1e-10
    )

    cosine_scores = np.dot(
        normalized_embeddings,
        query_embedding
    )

    dense_ranking = np.argsort(
        cosine_scores
    )[::-1]

    # 5. RRF fusion using top-20 candidates
    rrf_scores = {}

    dense_candidates = dense_ranking[:20]
    bm25_candidates = bm25_ranking[:20]

    for rank, index in enumerate(dense_candidates):
        rrf_scores[index] = (
            rrf_scores.get(index, 0)
            + 1 / (rrf_k + rank + 1)
        )

    for rank, index in enumerate(bm25_candidates):
        rrf_scores[index] = (
            rrf_scores.get(index, 0)
            + 1 / (rrf_k + rank + 1)
        )

    # 6. Final ranking
    ranked_indices = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )[:top_k]

    # 7. Return results
    results = []

    for index in ranked_indices:
        results.append({
            "text": chunks[index]["text"],
            "pages": chunks[index]["pages"],
            "cosine_similarity": float(
                cosine_scores[index]
            ),
            "rrf_score": float(
                rrf_scores[index]
            ),
            "chunk_index": int(index)
        })

    return results
