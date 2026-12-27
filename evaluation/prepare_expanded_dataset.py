
import json
import pickle
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "documents"
OUTPUT_DIR = PROJECT_ROOT / "evaluation"

# Find the Sample.pdf pickle containing the most chunks.
candidates = []

for path in PROCESSED_DIR.glob("*.pkl"):
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)

        if isinstance(data, dict):
            chunks = data.get("chunks", [])
            filename = data.get("filename", data.get("name", ""))
        else:
            chunks = data
            filename = ""

        if filename and "sample.pdf" not in str(filename).lower():
            continue

        if chunks:
            candidates.append((len(chunks), path, chunks))

    except Exception as e:
        print(f"Skipping {path.name}: {e}")

if not candidates:
    raise RuntimeError("No suitable Sample.pdf pickle found.")

_, selected_path, chunks = max(candidates, key=lambda x: x[0])

print(f"Selected: {selected_path}")
print(f"Total chunks: {len(chunks)}")

# Save chunks in readable JSON for inspection.
output = []

for i, chunk in enumerate(chunks):
    if isinstance(chunk, dict):
        text = chunk.get("text", "")
        pages = chunk.get("pages", [])
    else:
        text = str(chunk)
        pages = []

    output.append({
        "chunk_index": i,
        "pages": pages,
        "text": text
    })

output_path = OUTPUT_DIR / "sample_chunks.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print(f"\nExported {len(output)} chunks to:")
print(output_path)
