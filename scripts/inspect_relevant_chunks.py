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

selected = [45, 46, 71, 72, 73, 74, 76, 78, 80, 82, 84, 86, 88, 89, 90, 98, 99, 100, 101, 102, 103, 107, 108, 109, 110, 111]

for i in selected:
    print(f"\n{'=' * 60}")
    print(f"CHUNK {i} | PAGES {chunks[i]['pages']}")
    print(chunks[i]["text"])
