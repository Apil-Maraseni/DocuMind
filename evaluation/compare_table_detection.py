"""Offline Phase 2.2. Compare Strategy G with caption and numeric-row detection.
Use only locally generated, trusted DocuMind pickle files.
"""
import argparse
import json
import pickle
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "data/processed/documents"
OUTPUT = ROOT / "evaluation/.local_answers/unseen_v1"
DEFAULT = ["Sample.pdf", "cpu-sched.pdf", "1706.03762v7.pdf", "empsit_01052024.pdf"]
CAP = re.compile(r"^Table\s+([A-Z](?:-\d+)?|\d+(?:\.\d+)*)(?:[.:]|\s+[-–—])\s+(.+)$", re.I)
DOTS = re.compile(r"(?:\.\s*){3,}")
NUM = r"[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
ROW = re.compile(r"([^\W\d_][\w &'()/,–-]{0,78}?)\s*(?:\.\s*){3,}("
                 + NUM + r"(?:\s+" + NUM + r"){1,15})(?=\s|$)")
STOP = re.compile(r"^(?:CHAPTER\b|Figure\s+\d|\d+\.\d+(?:\.\d+)*\s+[A-Z])")


def lines_for(chunks):
    return [(i, s.strip()) for i, c in enumerate(chunks)
            for s in c["text"].splitlines() if s.strip()]


def numeric_block(lines, pos, step):
    """Require consecutive leader rows of uniform width. Preserve label/value origins."""
    members = []
    for offset in range(1, 25):
        n = pos + step * offset
        if not 0 <= n < len(lines):
            break
        idx, line = lines[n]
        if CAP.match(line) or STOP.match(line) or abs(idx - lines[pos][0]) > 8:
            break
        if not DOTS.search(line) and not re.fullmatch(NUM + r"(?:\s+" + NUM + r")*", line):
            break
        members.append(n)
    if not members:
        return None
    members.sort()
    data, offsets = "", []
    for n in members:
        idx, line = lines[n]
        offsets.append((len(data), len(data)+len(line), idx))
        data += line + " "
    cursor, rows = 0, []
    for match in ROW.finditer(data):
        if data[cursor:match.start()].strip():
            return None
        sources = sorted({i for a,b,i in offsets if a < match.end() and b > match.start()})
        rows.append(dict(label=match[1].strip(), values=match[2].split(), chunks=sources))
        cursor = match.end()
    if data[cursor:].strip() or len(rows) < 3 or len({len(r["values"]) for r in rows}) != 1:
        return None
    header = None
    h = members[0]-1
    if h >= 0:
        idx, line = lines[h]
        if (len(line) <= 160 and len(line.split()) >= 2 and not CAP.match(line)
                and not STOP.match(line) and not line.endswith(".")
                and 0 <= lines[members[0]][0]-idx <= 1):
            header = dict(chunk=idx, text=line)
    evidence = {lines[pos][0]} | {i for r in rows for i in r["chunks"]}
    if header:
        evidence.add(header["chunk"])
    return dict(position="below" if step == -1 else "above", chunks=sorted(evidence),
                header_candidate=header, rows=rows,
                split_labels=[r["label"] for r in rows if len(r["chunks"]) > 1])


def detect(chunks):
    lines = lines_for(chunks)
    found = []
    for pos, (idx, line) in enumerate(lines):
        m = CAP.match(line)
        if not m or DOTS.search(line) or len(line) > 300:
            continue
        result = dict(caption=line, number=m[1], caption_chunk=idx,
                      pages=chunks[idx].get("pages", []), status="caption_only")
        matches = [block for step in (-1, 1) if (block := numeric_block(lines, pos, step))]
        if len(matches) == 1:
            result.update(matches[0], status="structured_candidate")
        elif len(matches) > 1:
            result["status"] = "ambiguous"
        found.append(result)
    return found


def self_test():
    def scan(*parts):
        return detect([dict(text=s) for s in parts])
    cap = "Table X. Example data"
    rows = "Alpha.... 1 2 Beta.... 3 4 Gamma.... 5 6"
    assert scan("Name Low High", rows, cap)[0]["position"] == "below"
    assert scan("Table 2.1: Results", rows)[0]["position"] == "above"
    assert scan("Table 1. Results ......... 8") == []
    assert scan("Table A shows results in this chapter.") == []
    assert scan(rows, cap, rows)[0]["status"] == "ambiguous"
    assert scan(rows + " Delta.... 7", cap)[0]["status"] == "caption_only"
    assert scan("Name Low High", "Alpha.... 1 2 Beta....", "3 4 Gamma.... 5 6", cap)[0]["split_labels"] == ["Beta"]
    assert scan("Table B. Notes", "Just ordinary prose.")[0]["status"] == "caption_only"
    print("8 synthetic detection checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs="+", default=DEFAULT, help="Exact uploaded PDF names")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.check:
        return
    from src.table_enricher import build_table_index
    wanted = {name.casefold() for name in args.files}
    reports = []
    for file in sorted(DOCUMENTS.glob("*.pkl")):
        with file.open("rb") as stream:
            doc = pickle.load(stream)
        if not isinstance(doc, dict) or doc.get("filename","").casefold() not in wanted:
            continue
        chunks = doc["chunks"]
        tables, _ = build_table_index(chunks)
        baseline = [dict(caption=t["caption"], chunks=t["chunk_indices"]) for t in tables.values()]
        candidates = detect(chunks)
        print(doc["filename"], file.stem, "| chunks", len(chunks),
              "| Strategy G", len(baseline), "| caption candidates", len(candidates))
        for item in candidates:
            if "rows" in item:
                print("  Table", item["number"], "caption", item["position"],
                      "| chunks", item["chunks"], "| rows", len(item["rows"]),
                      "| split", item["split_labels"])
        reports.append(dict(filename=doc["filename"], document_id=file.stem, chunk_count=len(chunks),
                            strategy_g=baseline, candidates=candidates))
    missing = sorted(wanted - {r["filename"].casefold() for r in reports})
    if missing:
        print("Missing PDFs:", missing)
    if not reports:
        raise SystemExit("No matching document caches. Check --files and data/processed/documents.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dest = OUTPUT / datetime.now().strftime("table_detection_%Y%m%d_%H%M%S_%f.json")
    with dest.open("x", encoding="utf-8") as f:
        json.dump(dict(missing=missing, documents=reports), f, indent=2, ensure_ascii=False)
    print("Saved", dest)


if __name__ == "__main__":
    main()
