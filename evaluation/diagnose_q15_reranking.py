
import pickle
from pathlib import Path

from sentence_transformers import CrossEncoder


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "processed" / "documents"

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHUNK_98 = 98
CHUNK_103 = 103

QUESTIONS = [
    "How does Random Forest generate its final prediction?",

    "How does Random Forest produce its final classification "
    "from the predictions of individual decision trees?",

    "What is majority voting in Random Forest, and how does "
    "it determine the final class?",

    "How are predictions from individual decision trees "
    "combined to produce the final Random Forest output?",

    "How does Random Forest calculate the probability "
    "of landslide occurrence using its decision trees?"
]


# ==========================================
# LOAD DOCUMENT
# ==========================================

def load_document():

    files = list(DOCUMENTS_DIR.glob("*.pkl"))

    for file in files:

        with open(file, "rb") as f:
            document = pickle.load(f)

        if document["filename"] == "Sample.pdf":
            print("Loaded:", document["filename"])
            return document

    raise FileNotFoundError("Sample.pdf not found")


# ==========================================
# MAIN DIAGNOSTIC
# ==========================================

def main():

    document = load_document()
    chunks = document["chunks"]

    text_98 = chunks[CHUNK_98]["text"]
    text_103 = chunks[CHUNK_103]["text"]

    print("\n" + "=" * 70)
    print("CHUNK 98")
    print("=" * 70)
    print(text_98)

    print("\n" + "=" * 70)
    print("CHUNK 103")
    print("=" * 70)
    print(text_103)

    print("\nLoading cross-encoder...")
    reranker = CrossEncoder(MODEL_NAME)

    print("\n" + "=" * 70)
    print("Q15 CROSS-ENCODER DIAGNOSTIC")
    print("=" * 70)

    for i, question in enumerate(QUESTIONS, start=1):

        pairs = [
            [question, text_98],
            [question, text_103]
        ]

        scores = reranker.predict(pairs)

        score_98 = float(scores[0])
        score_103 = float(scores[1])

        difference = score_103 - score_98

        print(f"\nQuestion {i}: {question}")
        print(f"Chunk 98 score : {score_98:.6f}")
        print(f"Chunk 103 score: {score_103:.6f}")
        print(f"Score difference (103 - 98): {difference:.6f}")

        if difference > 0:
            print("Preferred chunk: 103")
        elif difference < 0:
            print("Preferred chunk: 98")
        else:
            print("Preferred chunk: Equal")

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()
