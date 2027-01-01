"""Offline regression checks for DocuMind Strategy H.

Run from the repository root with python -m evaluation.validate_table_reconstruction
Only use trusted local DocuMind caches and reports. Pickles can execute code.
"""
import argparse
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import pickle
from uuid import UUID

from src.table_reconstruction import (
    append_reconstructed_evidence as expand,
    build_reconstruction_index as build,
)

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "evaluation/.local_answers/unseen_v1"
CACHE = ROOT / "data/processed/documents"
BLS = "empsit_01052024.pdf"
EXPECTED = {"Sample.pdf": 147, "cpu-sched.pdf": 38,
            "1706.03762v7.pdf": 64, BLS: 444}
TARGETS = {"BLS09", "BLS10", "BLS11"}
# Hash of the actual Source 6 in the successful answers_GH experiment.
REFERENCE = "82e65c3b72e8a5f5cb2ddaefecc57f661df2f3a7a162fe55fe14e9cab72d7028"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load_documents(detection, cache):
    docs = {}
    for item in detection["documents"]:
        name = item["filename"]
        if name not in EXPECTED:
            continue
        uid = item["document_id"]
        check(str(UUID(uid)) == uid, "Invalid document ID")
        check(name not in docs, f"Multiple copies of {name} in detection report")
        path = cache / (uid + ".pkl")
        check(path.is_file(), f"Missing original cache for {name}: {path}. Check upload IDs.")
        with path.open("rb") as f:
            data = pickle.load(f)
        check(data["document_id"] == uid and data["filename"] == name, f"{name}: stale cache")
        check(len(data["chunks"]) == item["chunk_count"] == EXPECTED[name],
              f"{name}: chunk count changed. Refresh the frozen baselines before comparing.")
        docs[name] = dict(document_id=uid, filename=name, chunks=data["chunks"])
    check(set(docs) == set(EXPECTED), f"Missing documents: {set(EXPECTED)-set(docs)}")
    return docs


def source(doc, index):
    check(0 <= index < len(doc["chunks"]), "Chunk index out of range")
    c = doc["chunks"][index]
    return dict(document_id=doc["document_id"], filename=doc["filename"],
                chunk_index=index, text=c["text"], pages=c["pages"],
                locations=c.get("locations") or [], rerank_score=None)


def verify_extra(s, doc, anchors):
    check(s["document_id"] == doc["document_id"] and s["filename"] == BLS,
          "Wrong document on supplemental source")
    check(s["table_reconstructed"] and s["table_number"] == "A", "Wrong table")
    check(s["chunk_index"] == s["table_anchor_index"] in anchors, "Bad anchor")
    check(s["chunk_indices"] == [16, 17, 18, 19], "Wrong contributing chunks")
    check(s["table_header_index"] == 16 and s["table_caption_index"] == 19,
          "Header or caption origin mismatch")
    check(sha256(s["text"].encode()).hexdigest() == REFERENCE,
          "Supplement differs from the successful Source 6")
    origins = {r["label"]: r["chunk_indices"] for r in s["row_origins"]}
    check(len(origins) == 11 and origins["May"] == [17, 18]
          and origins["October"] == [18, 19], "Split row provenance mismatch")
    pages = {i:list(doc["chunks"][i]["pages"]) for i in s["chunk_indices"]}
    locations = [loc for i in pages for loc in doc["chunks"][i].get("locations") or []]
    check(s["pages_by_chunk"] == pages and s["pages"] == sorted(set(sum(pages.values(), []))),
          "Page provenance mismatch")
    check(s["locations"] == locations, "Location provenance mismatch")
    check(s["rerank_score"] is None, "Unexpected synthetic model score")


def validate(docs, baseline, report):
    indexes = {}
    bls = docs[BLS]
    uid = bls["document_id"]
    for name, doc in docs.items():
        snapshot = deepcopy(doc["chunks"])
        idx = build(doc)
        check(snapshot == doc["chunks"], f"{name}: index mutated chunks")
        check(idx.document_id == doc["document_id"] and idx.filename == name,
              f"{name}: wrong index identity")
        indexes[idx.document_id] = idx
        tables = [dict(number=t.number, chunks=list(t.chunk_indices), rows=len(t.rows),
                       chars=len(t.text)) for t in idx.tables]
        report["documents"][name] = dict(chunks=len(snapshot), tables=tables)
        print(name, "| chunks", len(snapshot), "| reconstructed tables", len(tables))
    check(len(indexes) == 4, "Duplicate document IDs")
    errors = report["errors"]
    for name, doc in docs.items():
        idx = indexes[doc["document_id"]]
        if len(idx.tables) != int(name == BLS):
            errors.append(f"{name}: unexpected table inventory. Review detected candidates.")
        triggered = []
        for i in range(len(doc["chunks"])):
            top = [source(doc, i)]
            out = expand(top, indexes)
            if len(out) != 1:
                triggered.append(i)
        report["documents"][name]["triggered_anchors"] = triggered
        if triggered != ([16,17,18,19] if name == BLS else []):
            errors.append(f"{name}: unexpected anchor set {triggered}")

    expected_ids = {f"{prefix}{i:02}" for prefix in ("OS","AI","BLS") for i in range(1,16)}
    check(len(baseline) == 45 and {r["id"] for r in baseline} == expected_ids,
          "Expected 45 distinct unseen questions")
    by_id = {d["document_id"]:d for d in docs.values()}
    for row in baseline:
        q = row["id"]
        doc = by_id[row["document_id"]]
        saved = row["sources"]
        ids = [s["chunk_index"] for s in saved]
        check(len(ids) == len(set(ids)) == 5, q+" invalid top five")
        top = [source(doc, i) for i in ids]
        check(all(all(c[k] == s[k] for k in ("document_id", "filename", "pages"))
                  for c,s in zip(top,saved)), q+" baseline metadata mismatch")
        before = deepcopy(top)
        out = expand(top, indexes)
        check(top == before and out[:5] == before and len(out) in (5,6),
              q+" changed original sources or exceeded budget")
        if len(out) == 6:
            report["supplemented"].append(q)
            if q in TARGETS:
                verify_extra(out[5], bls, set(ids) & {16,17,18,19})
                check(expand(out, indexes) == out, q+" duplicate supplement")
                check(expand(top, indexes, max_extra_chars=425) == top, q+" budget ignored")
        report["replayed"] += 1
    if set(report["supplemented"]) != TARGETS:
        errors.append("Expected supplements only for BLS09, BLS10 and BLS11")

    # Exercise saved document namespaces with deliberately colliding chunk numbers.
    other = docs["Sample.pdf"]
    mixed = [source(other,19), source(bls,19), source(other,16)]
    result = expand(mixed,indexes)
    check(len(result) == 4 and result[:3] == mixed, "Mixed-document selection failed")
    verify_extra(result[-1], bls, {19})
    for ids in ([16,17,18,19], [20,21]):
        top = [source(bls,i) for i in ids]
        check(expand(top,indexes) == top, "Complete table or unrelated context expanded")
    anchor = [source(bls,19)]
    check(expand(anchor,{}) == anchor, "Missing index handling failed")
    for i in (16,17,18,19):
        chunks = list(bls["chunks"])
        chunks[i] = dict(chunks[i], text="")
        damaged = build(dict(bls, chunks=chunks))
        check(expand(anchor,{uid:damaged}) == anchor, f"Accepted missing fragment {i}")
    report["edge_checks"] = "passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detection", type=Path,
                        default=LOCAL/"table_detection_20270101_140902_121933.json")
    parser.add_argument("--baseline", type=Path, default=LOCAL/"ALL_full.json")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    report = dict(documents={}, errors=[], replayed=0, supplemented=[], edge_checks="pending")
    try:
        docs = load_documents(read(args.detection), args.cache)
        validate(docs, read(args.baseline), report)
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    report["passed"] = not report["errors"]
    LOCAL.mkdir(parents=True, exist_ok=True)
    path = LOCAL / datetime.now().strftime("validation_H_%Y%m%d_%H%M%S_%f.json")
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("Replayed", report["replayed"], "| supplemented", report["supplemented"])
    print("Saved", path)
    for message in report["errors"]:
        print("FAIL", message)
    if not report["passed"]:
        raise SystemExit(1)
    print("PASS: four documents, 693 anchor probes and 45 saved rankings.")


if __name__ == "__main__":
    main()
