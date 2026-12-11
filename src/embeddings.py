
from sentence_transformers import SentenceTransformer


def load_embedding_model():

    model = SentenceTransformer("all-MiniLM-L6-v2")

    return model


def generate_embeddings(chunks, model):

    # Extract text from each chunk
    texts = [chunk["text"] for chunk in chunks]

    # Convert all chunks into numerical vectors
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return embeddings
