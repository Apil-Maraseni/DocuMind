"""Offline validation for DocuMind's Sample.pdf reference answers.

From the project root:
    python -m evaluation.validate_ground_truth
    python -m evaluation.validate_ground_truth --review Q20 Q34 Q36 Q72
    python -m evaluation.validate_ground_truth --review all

No model calls or writes to the source datasets. Only --review prints excerpts.
"""
import argparse
import json
import re
import sys
import unicodedata
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_IDS = [f"Q{i:02d}" for i in range(1, 76)]
REPORT = ROOT / "ground_truth_validation.json"


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(name):
    try:
        return json.loads((ROOT / name).read_text(encoding="utf-8-sig"),
                          object_pairs_hook=unique_keys)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{name}: {exc}") from exc


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def numbers(value):
    # A screening aid only. Rounding, ranges and units can require human review.
    value = re.sub(r"(?<=\d),(?=\d{3}\b)", "", value.replace("−", "-"))
    return {Decimal(n) for n in re.findall(r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?",
                                           re.sub(r"(?<=\d)-(?=\d)", " ", value))}


def words(value):
    return set(re.findall(r"[a-z]{4,}", normalize(value))) - {
        "this", "that", "with", "from", "were", "which", "their", "into",
        "study", "report", "used", "using", "also", "these", "have", "each",
    }


def index_questions(data, label, errors):
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError(f"{label}: expected an object with a questions list")
    rows = data["questions"]
    if data.get("document") != "Sample.pdf":
        errors.append(f"{label}: expected document Sample.pdf")
    if len(rows) != len(EXPECTED_IDS):
        errors.append(f"{label}: expected 75 questions, found {len(rows)}")
    result = {}
    for pos, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.get("id") not in EXPECTED_IDS:
            errors.append(f"{label}: invalid question ID at position {pos}")
            continue
        qid = row["id"]
        if qid in result:
            errors.append(f"{label}: duplicate {qid}")
        if qid != f"Q{pos:02d}":
            errors.append(f"{label}: {qid} out of sequence at position {pos}")
        if not nonempty(row.get("question")):
            errors.append(f"{label}: empty question for {qid}")
        result[qid] = row
    missing = sorted(set(EXPECTED_IDS) - result.keys())
    if missing:
        errors.append(f"{label}: missing {', '.join(missing)}")
    return result


def validate_chunks(rows, errors):
    if not isinstance(rows, list):
        raise ValueError("sample_chunks.json must contain a JSON array")
    if len(rows) != 147:
        errors.append(f"Expected 147 chunks for this benchmark, found {len(rows)}")
    chunks = {}
    for pos, row in enumerate(rows):
        if not isinstance(row, dict) or type(row.get("chunk_index")) is not int:
            errors.append(f"Invalid chunk at position {pos}")
            continue
        idx = row["chunk_index"]
        if idx != pos or idx in chunks:
            errors.append(f"Expected chunk {pos}, found {idx}. Check ordering and duplicates.")
        if not nonempty(row.get("text")):
            errors.append(f"Chunk {idx}: missing text")
            continue
        pages = row.get("pages")
        if not isinstance(pages, list) or not pages or any(
            type(p) is not int or p < 1 for p in pages
        ):
            errors.append(f"Chunk {idx}: invalid or missing page numbers")
            continue
        chunks[idx] = row
    return chunks


def valid_refs(refs, chunks, label, errors):
    if not isinstance(refs, list) or not refs or any(type(i) is not int for i in refs):
        errors.append(f"{label}: expected a nonempty list of integer chunk IDs")
        return False
    if len(set(refs)) != len(refs):
        errors.append(f"{label}: duplicate chunk IDs")
        return False
    missing = sorted(set(refs) - chunks.keys())
    if missing:
        errors.append(f"{label}: missing or invalid chunks {missing}")
        return False
    return True


def screen(row, chunks):
    """Check each alternative separately. Never equate word overlap with truth."""
    findings = []
    answer = row["reference_answer"]
    for group_no, group in enumerate(row["evidence_sets"], 1):
        evidence = "\n".join(chunks[i]["text"] for i in group)
        checks = []
        missing = sorted(numbers(answer) - numbers(evidence))
        if missing:
            checks.append("Check numeric values: " + ", ".join(map(str, missing)))
        terms = words(evidence)
        terms.update(w[:-1] for w in list(terms) if w.endswith("s"))
        for n, point in enumerate(row["key_points"], 1):
            tokens = words(point)
            if len(tokens) >= 3 and not tokens.intersection(terms):
                checks.append(f"Key point {n} has no shared content words")
        if checks:
            findings.append({"alternative": group_no, "chunks": group, "checks": checks})
    return findings


def validate():
    base = read_json("dataset_expanded.json")
    draft = read_json("ground_truth_answers.json")
    errors = []
    chunks = validate_chunks(read_json("sample_chunks.json"), errors)
    original = index_questions(base, "Benchmark", errors)
    answers = index_questions(draft, "Ground truth", errors)
    notes, flags, alternatives = [], {}, []
    seen = {}
    for qid in EXPECTED_IDS:
        if qid not in original or qid not in answers:
            continue
        row, src = answers[qid], original[qid]
        before = len(errors)
        for field in ("question", "relevant_chunks"):
            if row.get(field) != src.get(field):
                errors.append(f"{qid}: {field} differs from dataset_expanded.json")
        if nonempty(row.get("question")):
            key = normalize(row["question"])
            if key in seen:
                errors.append(f"{qid}: duplicate question of {seen[key]}")
            seen[key] = qid
        valid_refs(src.get("relevant_chunks"), chunks, qid + " benchmark", errors)
        valid_refs(row.get("relevant_chunks"), chunks, qid + " labels", errors)
        if not nonempty(row.get("reference_answer")):
            errors.append(f"{qid}: empty reference_answer")
        points = row.get("key_points")
        if not isinstance(points, list) or not points or not all(map(nonempty, points)):
            errors.append(f"{qid}: key_points must contain nonempty strings")
        elif len(set(map(normalize, points))) != len(points):
            errors.append(f"{qid}: duplicate key points")
        if "grading_note" in row:
            if nonempty(row["grading_note"]):
                notes.append(qid)
            else:
                errors.append(f"{qid}: empty grading_note")
        groups = row.get("evidence_sets")
        if not isinstance(groups, list) or not groups:
            errors.append(f"{qid}: evidence_sets must contain at least one group")
            continue
        if len(groups) > 1:
            alternatives.append(qid)
        unique = set()
        for n, group in enumerate(groups, 1):
            if valid_refs(group, chunks, f"{qid} evidence set {n}", errors):
                signature = frozenset(group)
                if signature in unique:
                    errors.append(f"{qid}: repeated evidence alternative")
                unique.add(signature)
        if len(errors) == before:
            checks = screen(row, chunks)
            if checks:
                flags[qid] = checks
    report = {
        "document": draft.get("document"),
        "structural_validation": "FAILED" if errors else "PASSED",
        "factual_review": "Manual review required",
        "question_count": len(answers),
        "usable_chunk_count": len(chunks),
        "errors": errors,
        "questions_with_notes": notes,
        "questions_with_alternatives": alternatives,
        "review_flags": flags,
        "review_queue": sorted(set(notes) | set(flags)),
    }
    return report, answers, chunks


def review(row, chunks):
    print("\n" + "=" * 72)
    print(row["id"], row["question"])
    print("Reference:", row["reference_answer"])
    for n, point in enumerate(row["key_points"], 1):
        print(f"  {n}. {point}")
    if row.get("grading_note"):
        print("Grading note:", row["grading_note"])
    print("Original retrieval labels:", row["relevant_chunks"])
    for n, group in enumerate(row["evidence_sets"], 1):
        print(f"\nAlternative {n} (read these chunks together): {group}")
        for idx in group:
            chunk = chunks[idx]
            print(f"\n--- Chunk {idx}, pages {chunk['pages']} ---")
            print(chunk["text"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", nargs="+", default=[], metavar="ID",
                        help="Question IDs, all, or flagged (includes grading notes)")
    args = parser.parse_args()
    requested = [q.upper() for q in args.review]
    if requested not in (["ALL"], ["FLAGGED"]) and any(
        q not in EXPECTED_IDS for q in requested
    ):
        parser.error("Use Q01 through Q75, or all or flagged alone")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        report, answers, chunks = validate()
    except ValueError as exc:
        print("INPUT ERROR:", exc, file=sys.stderr)
        print("No report written for this run.", file=sys.stderr)
        return 1
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print("Structural validation:", report["structural_validation"])
    print("Questions:", report["question_count"])
    print("Usable chunks:", report["usable_chunk_count"])
    print("Report:", REPORT)
    if report["errors"]:
        for issue in report["errors"][:15]:
            print("ERROR:", issue)
        return 1
    print("Questions with grading notes:", len(report["questions_with_notes"]))
    print("Questions with evidence alternatives:", len(report["questions_with_alternatives"]))
    print("Questions with screening flags:", len(report["review_flags"]))
    print("Priority review:", ", ".join(report["review_queue"]) or "None")
    print("Factual review is still required. Flags are hints, not grading decisions.")
    if requested == ["ALL"]:
        requested = EXPECTED_IDS
    elif requested == ["FLAGGED"]:
        requested = report["review_queue"]
    for qid in dict.fromkeys(requested):
        for flag in report["review_flags"].get(qid, []):
            print(qid, "alternative", flag["alternative"], " | ".join(flag["checks"]))
        review(answers[qid], chunks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
