
from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import chunk_pages


pdf_path = "data/documents/sample.pdf"

# Step 1: Extract PDF text
pages = extract_text_from_pdf(pdf_path)

# Step 2: Perform continuous chunking
all_chunks = chunk_pages(
    pages,
    chunk_size=300,
    overlap=50
)

# Step 3: Display results
print(f"Total pages: {len(pages)}")
print(f"Total chunks: {len(all_chunks)}")

# Step 4: Inspect first five chunks
for i, chunk in enumerate(all_chunks[:5]):

    print(f"\n--- Chunk {i + 1} ---")

    print(f"Source pages: {chunk['pages']}")

    print(chunk["text"][:300])
