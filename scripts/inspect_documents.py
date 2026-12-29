
import pickle
from pathlib import Path

DOCS_DIR = Path("data/processed/documents")
BATCH_SIZE = 10

if not DOCS_DIR.exists():
    print("Document directory not found.")
    exit()

sample_found = False

for file_path in DOCS_DIR.glob("*.pkl"):
    try:
        with open(file_path, "rb") as f:
            document = pickle.load(f)
    except Exception as e:
        print(f"Could not read {file_path.name}: {e}")
        continue

    filename = document.get("filename", "Unknown")

    if "sample.pdf" not in filename.lower():
        continue

    sample_found = True
    chunks = document.get("chunks", [])

    print("\n" + "=" * 60)
    print(f"File: {filename}")
    print(f"Document ID: {document.get('document_id')}")
    print(f"Total chunks: {len(chunks)}")
    print("=" * 60)

    for start in range(0, len(chunks), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(chunks))

        print(f"\nCHUNKS {start} TO {end - 1}")

        for i in range(start, end):
            chunk = chunks[i]

            print(
                f"\n--- Chunk {i} | "
                f"Pages: {chunk.get('pages', [])} ---"
            )
            print(chunk.get("text", "")[:300].replace("\n", " "))

        if end < len(chunks):
            choice = input(
                "\nPress Enter for next 10 chunks, "
                "or type q to stop: "
            ).strip().lower()

            if choice == "q":
                break

    break

if not sample_found:
    print("Sample.pdf was not found in the saved documents.")
