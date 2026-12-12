
from sentence_transformers import SentenceTransformer
import numpy as np


def load_embedding_model():

    model = SentenceTransformer("all-MiniLM-L6-v2")

    return model


def generate_embeddings(chunks, model):

    # Extract text from each chunk
    texts = [chunk["text"] for chunk in chunks]

    # Check input lengths before embedding
    token_lengths = [
        len(
            model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False
            )["input_ids"]
        )
        for text in texts
    ]

    print("\n========== EMBEDDING VALIDATION ==========")
    print("Total texts:", len(texts))
    print("Maximum input tokens:", max(token_lengths))
    print("Model maximum sequence length:", model.max_seq_length)
    print("Inputs exceeding model limit:", sum(
        length > model.max_seq_length
        for length in token_lengths
    ))
    print("==========================================")

    # Generate embeddings with explicit truncation
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings.astype(np.float32)
