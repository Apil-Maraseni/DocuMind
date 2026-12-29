import sys
sys.stdout.reconfigure(encoding="utf-8")

from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import chunk_pages
from src.embeddings import load_embedding_model

pages = extract_text_from_pdf("data/documents/sample.pdf")

model = load_embedding_model()

chunks = chunk_pages(
    pages,
    model.tokenizer,
    chunk_size=200,
    overlap=40
)

queries = [
    "Which machine learning algorithms were used in the project?",
    "What factors were used for landslide susceptibility mapping?",
    "How was the dataset prepared for model training?",
    "What were the performance results of Random Forest and XGBoost?",
    "What are the limitations of the proposed study?"
]

start = 125
end = 150

for i in range(start, min(end, len(chunks))):
    chunk = chunks[i]
    print(f"\nChunk {i} | Pages: {chunk['pages']}")
    print(chunk["text"][:250])
