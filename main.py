
from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import chunk_pages
from src.embeddings import load_embedding_model, generate_embeddings
from src.retriever import retrieve_relevant_chunks
from src.hybrid_retriever import hybrid_retrieve

pdf_path = "data/documents/sample.pdf"

# Step 1: Extract PDF text
pages = extract_text_from_pdf(pdf_path)

# Step 2: Load embedding model
model = load_embedding_model()

# Step 3: Generate chunks
chunks = chunk_pages(
    pages,
    tokenizer=model.tokenizer,
    chunk_size=200,
    overlap=40
)
# Check chunk lengths before embedding
for i, chunk in enumerate(chunks):

    token_count = len(
        model.tokenizer(
            chunk["text"],
            add_special_tokens=True,
            truncation=False
        )["input_ids"]
    )

    if token_count > model.max_seq_length:

        print(f"\nOversized chunk: {i + 1}")
        print(f"Token count: {token_count}")
        print(f"Source pages: {chunk['pages']}")

# Diagnose chunk token lengths
token_lengths = []

for i, chunk in enumerate(chunks):

    token_count = len(
        model.tokenizer.encode(
            chunk["text"],
            add_special_tokens=True,
            truncation=False
        )
    )

    token_lengths.append(token_count)

    if token_count > model.max_seq_length:
        print(f"\nOversized chunk: {i + 1}")
        print(f"Token count: {token_count}")
        print(f"Source pages: {chunk['pages']}")

print("\nMaximum chunk length:", max(token_lengths))
print("Chunks exceeding limit:", sum(
    length > model.max_seq_length for length in token_lengths
))
# Step 4: Generate embeddings
embeddings = generate_embeddings(chunks, model)

print(f"Total pages: {len(pages)}")
print(f"Total chunks: {len(chunks)}")
print(f"Embedding shape: {embeddings.shape}")


query = "Which machine learning algorithms were used in the project?"

results = hybrid_retrieve(
    query,
    chunks,
    embeddings,
    model,
    top_k=10
)

for i, result in enumerate(results):

    print(f"\n--- Result {i+1} ---")
    print("Pages:", result["pages"])
    print("Cosine:", round(result["cosine_similarity"], 4))
    print("RRF:", round(result["rrf_score"], 5))
    print("Text:", result["text"])


# Check actual tokenizer lengths
token_lengths = [
    len(model.tokenizer(
        chunk["text"],
        truncation=False
    )["input_ids"])
    for chunk in chunks
]

print("\n========== TOKEN LENGTH CHECK ==========")
print("Maximum actual token length:", max(token_lengths))
print("Model maximum sequence length:", model.max_seq_length)

long_chunks = [
    (i, chunks[i]["pages"], length)
    for i, length in enumerate(token_lengths)
    if length > model.max_seq_length
]

print("Chunks exceeding model limit:", len(long_chunks))

for index, pages, length in long_chunks:
    print(f"Chunk {index} | Pages: {pages} | Tokens: {length}")

print("========================================")
