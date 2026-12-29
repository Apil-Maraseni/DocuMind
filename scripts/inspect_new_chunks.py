
from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import chunk_pages
from src.embeddings import load_embedding_model

pdf_path = "data/documents/sample.pdf"

pages = extract_text_from_pdf(pdf_path)

model = load_embedding_model()

chunks = chunk_pages(
    pages,
    model.tokenizer,
    chunk_size=200,
    overlap=40
)

print("\n========== CHUNK STATISTICS ==========")
print("Total chunks:", len(chunks))

lengths = [
    len(model.tokenizer.encode(
        chunk["text"],
        add_special_tokens=True
    ))
    for chunk in chunks
]

print("Shortest:", min(lengths))
print("Longest:", max(lengths))
print("Average:", sum(lengths) / len(lengths))
print("Exceeding model limit:", sum(
    length > model.max_seq_length
    for length in lengths
))

print("\n========== METHODOLOGY CHUNKS ==========")

for i, chunk in enumerate(chunks):

    if any(
        page in chunk["pages"]
        for page in [41, 42, 43]
    ):

        print(f"\nChunk {i} | Pages: {chunk['pages']}")
        print(chunk["text"])
