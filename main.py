
from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import chunk_pages
from src.embeddings import load_embedding_model, generate_embeddings


pdf_path = "data/documents/sample.pdf"

# Step 1: Extract PDF text
pages = extract_text_from_pdf(pdf_path)

# Step 2: Load embedding model
model = load_embedding_model()

# Step 3: Generate chunks using the model's tokenizer
chunks = chunk_pages(
    pages,
    tokenizer=model.tokenizer,
    chunk_size=200,
    overlap=40
)

# Step 4: Check token lengths
token_lengths = [
    len(model.tokenizer(
        chunk["text"],
        add_special_tokens=True,
        truncation=False
    )["input_ids"])
    for chunk in chunks
]

print("Model maximum sequence length:", model.max_seq_length)
print("Longest chunk:", max(token_lengths))
print("Chunks exceeding model limit:", sum(
    length > model.max_seq_length for length in token_lengths
))

# Step 5: Generate embeddings
embeddings = generate_embeddings(chunks, model)

# Step 6: Display results
print("\nTotal pages:", len(pages))
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
