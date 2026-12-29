from main import build_chunks
from src.embeddings import load_embedding_model

model = load_embedding_model()
pages, chunks = build_chunks(model)

for i in [71, 72, 73, 74, 76, 78, 80, 82, 84, 86, 88, 89, 90]:

    print(f"\n========== CHUNK {i} ==========")
    print(chunks[i]["text"])