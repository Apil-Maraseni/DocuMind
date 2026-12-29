import json
from pathlib import Path


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

ORIGINAL_PATH = BASE_DIR / "dataset.json"
EXPANSION_PATH = BASE_DIR / "dataset_expansion_draft.json"
CHUNKS_PATH = BASE_DIR / "sample_chunks.json"
OUTPUT_PATH = BASE_DIR / "dataset_expanded.json"


# ==================================================
# LOAD JSON
# ==================================================

def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def main():

    original = load_json(ORIGINAL_PATH)
    expansion = load_json(EXPANSION_PATH)
    chunks = load_json(CHUNKS_PATH)

    original_questions = original["questions"]
    additional_questions = expansion["questions"]

    print("Original questions:", len(original_questions))
    print("Additional questions:", len(additional_questions))
    print("Available chunks:", len(chunks))

    # Verify document consistency
    if original["document"] != expansion["document"]:
        raise ValueError("Document names do not match.")

    # Verify question counts
    if len(original_questions) != 25:
        raise ValueError("Expected 25 original questions.")

    if len(additional_questions) != 50:
        raise ValueError("Expected 50 additional questions.")

    # Combine datasets
    questions = original_questions + additional_questions

    valid_chunks = {
        chunk["chunk_index"] for chunk in chunks
    }

    seen_ids = set()
    seen_questions = set()
    multi_chunk_count = 0

    # ==================================================
    # VALIDATION
    # ==================================================

    for position, item in enumerate(questions, start=1):

        question_id = item["id"]
        question = item["question"].strip()
        relevant = item["relevant_chunks"]

        expected_id = f"Q{position:02d}"

        if question_id != expected_id:
            raise ValueError(
                f"Expected {expected_id}, found {question_id}"
            )

        if question_id in seen_ids:
            raise ValueError(f"Duplicate ID: {question_id}")

        normalized = " ".join(question.casefold().split())

        if not normalized:
            raise ValueError(f"Empty question: {question_id}")

        if normalized in seen_questions:
            raise ValueError(
                f"Duplicate question: {question_id}"
            )

        if not isinstance(relevant, list) or not relevant:
            raise ValueError(
                f"Missing relevant chunks: {question_id}"
            )

        if any(type(index) is not int for index in relevant):
            raise ValueError(
                f"Invalid chunk type: {question_id}"
            )

        if len(relevant) != len(set(relevant)):
            raise ValueError(
                f"Duplicate chunk references: {question_id}"
            )

        for index in relevant:
            if index not in valid_chunks:
                raise ValueError(
                    f"{question_id}: Invalid chunk {index}"
                )

        if len(relevant) > 1:
            multi_chunk_count += 1

        seen_ids.add(question_id)
        seen_questions.add(normalized)

    print("\n========== VALIDATION ==========")
    print("Document consistency: PASSED")
    print("Question ID sequence: PASSED")
    print("Duplicate question check: PASSED")
    print("Chunk reference check: PASSED")
    print("================================")

    # ==================================================
    # SAVE COMBINED DATASET
    # ==================================================

    output = {
        "document": original["document"],
        "questions": questions
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n========== DATASET SUMMARY ==========")
    print("Total questions:", len(questions))
    print("Single-chunk questions:", len(questions) - multi_chunk_count)
    print("Multi-chunk questions:", multi_chunk_count)
    print("=====================================")

    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()