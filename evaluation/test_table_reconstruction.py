"""Offline experiment for monthly revision tables with a trailing caption.

Run from the repository root with python -m evaluation.test_table_reconstruction
Uses the saved diagnostic chunks only. No production imports or model calls.
"""
import argparse
import json
import re
from decimal import Decimal
from pathlib import Path

LOCAL = Path(__file__).resolve().parent / ".local_answers" / "unseen_v1"
MONTHS = ("January February March April May June July August September "
          "October November December").split()
MONTH = "(?:" + "|".join(MONTHS) + ")"
HEADER = re.compile(r"(?im)^Month\s+As First Published\s+As Revised\s+Change[ \t]*$")
CAPTION = re.compile(r"(?im)^Table\s+([A-Z]|\d+(?:\.\d+)*)[.:]\s*([^\n]+)")
SPAN = re.compile(r"(" + MONTH + r")\s*[-–—]\s*(" + MONTH + r")\b", re.I)
NUM = r"([+\-−]?\d+(?:\.\d+)?)"
ROW = re.compile(r"(" + MONTH + r")\s*\.{3,}\s*" + NUM + r"\s+" + NUM + r"\s+" + NUM + r"(?=\s|$)", re.I)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def reconstruct(chunks):
    # Offsets map each match back to the unmodified original text.
    parts, offsets, cursor = [], {}, 0
    for idx, text in sorted(chunks.items()):
        offsets[idx] = (cursor, cursor + len(text))
        parts.append(text)
        cursor += len(text) + 1
    text = "\n".join(parts)

    def origins(start, end):
        return [i for i, (a, b) in offsets.items() if a < end and b > start]

    headers = list(HEADER.finditer(text))
    require(len(headers) == 1, "Expected a single monthly revision header")
    header = headers[0]
    caption = CAPTION.search(text, header.end())
    require(caption, "Missing trailing caption")
    span = SPAN.search(caption[2])
    require(span, "Caption does not establish the month range")
    expected = MONTHS[MONTHS.index(span[1].title()):MONTHS.index(span[2].title()) + 1]
    require(expected, "Unsupported month range")
    members = origins(header.start(), caption.end())
    require(members == list(range(members[0], members[-1]+1)), "Nonadjacent fragments")
    rows = []
    cursor = header.end()
    for match in ROW.finditer(text, cursor, caption.start()):
        require(not text[cursor:match.start()].strip(), "Unparsed data between rows")
        values = [v.replace("−", "-") for v in match.groups()[1:]]
        original, revised, change = map(Decimal, values)
        require(revised - original == change, "Inconsistent change for " + match[1])
        rows.append(dict(month=match[1].title(), original=values[0], revised=values[1],
                         change=values[2], chunks=origins(*match.span())))
        cursor = match.end()
    require(not text[cursor:caption.start()].strip(), "Incomplete last row")
    require([r["month"] for r in rows] == expected, "Missing, duplicated or reordered month")
    return dict(caption=caption[0], header=header[0], evidence_chunks=members,
                rows=rows, split_rows=[r["month"] for r in rows if len(r["chunks"]) > 1],
                changed_rows=[r for r in rows if Decimal(r["change"]) != 0])


def evaluate(case):
    require(case["baseline_match"], "Baseline replay differs")
    records = {c["chunk_index"]: c for c in case["chunks"]}
    chunks = {i: c["original_text"] for i,c in records.items() if c["expected_page_overlap"]}
    table = reconstruct(chunks)
    members = table["evidence_chunks"]
    final = case["rankings"]["final"]
    anchors = [i for i in final if i in members]
    require(anchors, "No final chunk overlaps the table")
    # Benchmark assertions only. The parser never receives the reference answer.
    require(len(table["rows"]) == 11, "Unexpected number of rows")
    require([(r["month"], r["original"], r["revised"], r["change"])
             for r in table["changed_rows"]] == [("October","3.9","3.8","-0.1")],
            "Unexpected revision")
    rejected = []
    for i in members:
        subset = chunks.copy()
        del subset[i]
        try:
            reconstruct(subset)
        except ValueError:
            rejected.append(i)
        else:
            raise ValueError(f"Accepted incomplete table missing chunk {i}")
    return dict(id=case["id"], original_top5=final, anchors=anchors,
                missing_from_top5=[i for i in members if i not in final],
                missing_from_pool=[i for i in members if i not in case["rankings"]["hybrid"]],
                required_removals_rejected=rejected,
                chunk_pages={i:records[i]["pages"] for i in members}, table=table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path)
    args = parser.parse_args()
    path = args.diagnostics
    if path is None:
        paths = list(LOCAL.glob("diagnostics_*.json"))
        if len(paths) != 1:
            parser.error("Specify --diagnostics PATH to select exactly one report")
        path = paths[0]
    source = json.loads(path.read_text(encoding="utf-8-sig"))
    cases = {r["id"]:r for r in source["results"]}
    results = [evaluate(cases[key]) for key in ("BLS09","BLS11")]
    require(cases["BLS09"]["document_id"] == cases["BLS11"]["document_id"],
            "Different document IDs")
    require(results[0]["table"] == results[1]["table"], "Inconsistent reconstructed tables")
    for item in results:
        print(item["id"], "anchors", item["anchors"], "missing from top 5",
              item["missing_from_top5"], "missing from pool", item["missing_from_pool"])
    table = results[0]["table"]
    print(table["caption"])
    print("Month        First  Revised  Change  Chunks")
    for r in table["rows"]:
        print(f"{r['month']:<12} {r['original']:>5} {r['revised']:>8} {r['change']:>7}  {r['chunks']}")
    print("Split rows:", table["split_rows"])
    print("All checks passed, including missing-fragment tests.")
    output = path.with_name("monthly_reconstruction_" + path.stem + ".json")
    report = dict(input=path.name, mode="expected-page diagnostic only", results=results)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved", output)


if __name__ == "__main__":
    main()
