"""Offline G versus G + a bounded reconstructed source (experimental H).

Run: python -m evaluation.compare_table_reconstruction
Reads JSON only. No models, pickle loading, network calls or production changes.
"""
import argparse
import json
import re
from datetime import datetime
from decimal import Decimal
from pathlib import Path

LOCAL = Path(__file__).resolve().parent / ".local_answers" / "unseen_v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def select(path, pattern):
    if path:
        return path
    matches = sorted(LOCAL.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(f"Found {len(matches)} files for {pattern}. Specify the input explicitly.")
    return matches[0]


def unique(rows, key):
    result = {r[key]: r for r in rows}
    require(len(rows) == len(result), f"Duplicate {key}")
    return result


def original_chunks(diagnostics):
    # All available original fragments, regardless of expected pages or query labels.
    docs = {}
    for row in diagnostics:
        if not row["baseline_match"]:
            continue
        chunks = docs.setdefault(row["document_id"], {})
        for c in row["chunks"]:
            idx = c["chunk_index"]
            item = (c["original_text"], c["pages"])
            require(chunks.setdefault(idx, item) == item, f"Inconsistent chunk {idx}")
    return docs


def clean(value):
    return " ".join(value.split())


def verify(table, raw):
    """Verify row order, boundaries and origins against the original fragments."""
    ids = table["chunks"]
    require(ids and ids == list(range(ids[0], ids[-1]+1)), "Nonconsecutive evidence")
    require(all(i in raw for i in ids), "Missing raw chunks in diagnostics")
    header = table.get("header_candidate")
    require(header and header["chunk"] in ids, "Missing column header")
    require(table["caption_chunk"] in ids, "Missing caption origin")
    text, spans = "", []
    for i in ids:
        part, pages = raw[i]
        require(pages, "Missing page metadata")
        spans.append((len(text), len(text)+len(part), i))
        text += part + "\n"

    def origins(start, end):
        return [i for a,b,i in spans if a < end and b > start]

    def locate(value, idx):
        found = [m for m in re.finditer(re.escape(value), text)
                 if origins(*m.span()) == [idx]]
        require(len(found) == 1, "Ambiguous or missing caption/header")
        return found[0]

    head = locate(header["text"], header["chunk"])
    cap = locate(table["caption"], table["caption_chunk"])
    below = table["position"] == "below"
    require(head.end() <= cap.start() if below else cap.end() <= head.start(),
            "Caption and header order mismatch")
    rows = table["rows"]
    require(len(rows) >= 3 and len({len(r["values"]) for r in rows}) == 1,
            "Insufficient rows or inconsistent width")
    require(len({r["label"].casefold() for r in rows}) == len(rows), "Duplicate labels")
    cursor = head.end()
    rendered = [table["caption"], header["text"]]
    for row in rows:
        values = row["values"]
        require(len(values) >= 2 and all(re.fullmatch(
            r"[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?", v) for v in values),
            "Unexpected numeric field")
        pattern = (r"\s*(" + re.escape(row["label"]) + r"\s*(?:\.\s*){3,}"
                   + r"\s+".join(map(re.escape, values)) + r")(?=\s|$)")
        match = re.compile(pattern).match(text, cursor)
        require(match is not None, "Row does not match raw evidence: " + row["label"])
        require(origins(*match.span(1)) == row["chunks"], "Wrong fragment attribution")
        cursor = match.end()
        rendered.append(" | ".join([row["label"], *values]))
    if below:
        require(not text[cursor:cap.start()].strip() and cursor <= cap.start(),
                "Extra content before trailing caption")
    else:
        require(not text[cursor:].strip(), "Unverified trailing content")
    return dict(text="\n".join(rendered), chunks=ids,
                pages=sorted({p for i in ids for p in raw[i][1]}),
                pages_by_chunk={i:raw[i][1] for i in ids}, rows=rows,
                header_chunk=header["chunk"], caption_chunk=table["caption_chunk"],
                caption=table["caption"], number=table["number"])


def supplement(top, candidates, limit):
    # Independent of question IDs, expected pages, reference answers and gold labels.
    matches = [t for t in candidates if set(t["chunks"]).intersection(top)
               and not set(t["chunks"]).issubset(top)]
    if not matches:
        return None, "no incomplete table anchored"
    if len(matches) > 1:
        return None, "ambiguous anchors"
    if len(matches[0]["text"]) > limit:
        return None, "over character budget"
    return matches[0], "added"


def audit(doc, top, extra):
    # Benchmark assertions only. They never participate in selecting a table.
    if doc["filename"].casefold() != "empsit_01052024.pdf":
        return None
    ids = set(top)
    if extra:
        ids.update(extra["chunks"])
    return dict(header_and_october={16,18,19} <= ids,
                complete_fragments={16,17,18,19} <= ids)


def revision_check(extra):
    if not extra or clean(extra["text"].splitlines()[1]) != "Month As First Published As Revised Change":
        return False
    rows = extra["rows"]
    months = "January February March April May June July August September October November".split()
    if [r["label"] for r in rows] != months:
        return False
    changes = []
    for row in rows:
        if len(row["values"]) != 3:
            return False
        a,b,c = [Decimal(x.replace("−","-").replace(",","").rstrip("%")) for x in row["values"]]
        if b-a != c:
            return False
        if c:
            changes.append((row["label"],a,b,c,row["chunks"]))
    return changes == [("October", Decimal("3.9"), Decimal("3.8"), Decimal("-0.1"), [18,19])]


def compare(detection, diagnostics, baseline, limit):
    docs = unique(detection["documents"], "document_id")
    diag = unique(diagnostics["results"], "id")
    raw = original_chunks(diag.values())
    inventory, verified, rejected = [], {}, []
    for uid, doc in docs.items():
        legacy = doc["strategy_g"]
        tables = []
        for candidate in doc["candidates"]:
            if candidate["status"] != "structured_candidate":
                continue
            try:
                item = verify(candidate, raw.get(uid, {}))
            except ValueError as exc:
                rejected.append(dict(document=doc["filename"], caption=candidate["caption"],
                                     reason=str(exc)))
                continue
            tables.append(item)
        verified[uid] = tables
        inventory.append(dict(document=doc["filename"], strategy_g=legacy,
                              verified_supplements=tables))
    results = []
    for key, row in unique(baseline, "id").items():
        uid = row["document_id"]
        require(uid in docs, f"{key}: unknown document ID")
        doc = docs[uid]
        sources = row["sources"]
        top = [s["chunk_index"] for s in sources]
        require(len(top) == len(set(top)) == 5, f"{key}: expected five distinct sources")
        require(all(s["document_id"] == uid and s["filename"] == doc["filename"]
                    and 0 <= s["chunk_index"] < doc["chunk_count"] for s in sources),
                f"{key}: invalid source metadata")
        base_chars = None
        if key in diag:
            d = diag[key]
            require(d["baseline_match"] and d["document_id"] == uid and
                    d["question"] == row["question"] and d["rankings"]["final"] == top,
                    f"{key}: replay differs from baseline")
            chunks = unique(d["chunks"], "chunk_index")
            base_chars = sum(len(chunks[i]["replayed_generation_text"].strip()) for i in top)
        extra, reason = supplement(top, verified[uid], limit)
        added = len(extra["text"]) if extra else 0
        context = [dict(source_number=i, chunk_index=s["chunk_index"], pages=s["pages"])
                   for i,s in enumerate(sources, 1)]
        augmented = context.copy()
        if extra:
            augmented.append(dict(source_number=6, chunk_indices=extra["chunks"],
                                  pages=extra["pages"], text=extra["text"]))
        require(augmented[:5] == context, "Original citations changed")
        results.append(dict(id=key, question=row["question"], document_id=uid,
                            filename=doc["filename"], G=context, H=augmented, reason=reason,
                            G_chars=base_chars, H_chars=None if base_chars is None else base_chars+added,
                            added_chars=added, G_evidence=audit(doc,top,None),
                            H_evidence=audit(doc,top,extra),
                            revision_verified=revision_check(extra) if key in ("BLS09","BLS11") else None))
    changed = [r["id"] for r in results if r["added_chars"]]
    checks = {r["id"]:r["revision_verified"] for r in results if r["revision_verified"] is not None}
    summary = dict(queries=len(results), supplemented=changed, unchanged=len(results)-len(changed),
                   outside_table_A_cases=sorted(set(changed)-{"BLS09","BLS10","BLS11"}),
                   revision_checks=checks, max_added_chars=max((r["added_chars"] for r in results),default=0),
                   exact_replay_text_sizes=sum(r["G_chars"] is not None for r in results),
                   rejected_candidates=len(rejected))
    return dict(summary=summary, supplemental_character_limit=limit, inventory=inventory,
                rejected=rejected, results=results,
                scope="Frozen top five plus optional sixth source. Text characters exclude prompt formatting. "
                      "Pages are fragment ranges. No live reranking, answer generation or citation scoring.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detection", type=Path)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--baseline", type=Path, default=LOCAL/"ALL_full.json")
    parser.add_argument("--max-extra-chars", type=int, default=1200)
    parser.add_argument("--check", action="store_true", help="Run comparison without writing output")
    args = parser.parse_args()
    if args.max_extra_chars < 0:
        parser.error("Budget must be nonnegative")
    paths = [select(args.detection,"table_detection_*.json"),
             select(args.diagnostics,"diagnostics_*.json"),args.baseline]
    report = compare(*(load(p) for p in paths), args.max_extra_chars)
    report["inputs"] = [p.name for p in paths]
    print(json.dumps(report["summary"],indent=2))
    for r in report["results"]:
        if r["added_chars"] or r["revision_verified"] is not None:
            print(r["id"], r["reason"], "| added chars",r["added_chars"],
                  "| full table fragments",r["G_evidence"],"->",r["H_evidence"])
    if not args.check:
        LOCAL.mkdir(parents=True, exist_ok=True)
        target = LOCAL / datetime.now().strftime("reconstruction_GH_%Y%m%d_%H%M%S_%f.json")
        with target.open("x", encoding="utf-8") as f:
            json.dump(report,f,indent=2,ensure_ascii=False)
        print("Saved",target)


if __name__ == "__main__":
    main()
