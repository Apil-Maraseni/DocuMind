"""Offline Strategy E parity checks. Run python -m evaluation.validate_table_enricher."""
import json
from copy import deepcopy
from math import isclose
from pathlib import Path
from statistics import mean

from src.context_enricher import build_context_index, enrich_candidates
from src.table_enricher import (
    build_table_indexes, enrich_table_candidates, expand_table_evidence,
)

HERE = Path(__file__).resolve().parent
C = "C - Table header enrichment"
E = "E - Header + table expansion"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def candidate(doc, i):
    chunk = doc["chunks"][i]
    return dict(document_id=doc["document_id"], filename=doc["filename"],
                chunk_index=i, text=chunk["text"], pages=chunk["pages"],
                locations=chunk.get("locations", []))


def ids(items):
    return [item["chunk_index"] for item in items]


def verify_source(item, doc, tag):
    chunk = doc["chunks"][item["chunk_index"]]
    expected = dict(document_id=doc["document_id"], filename=doc["filename"],
                    original_text=chunk["text"], pages=chunk["pages"],
                    locations=chunk.get("locations", []))
    for field, value in expected.items():
        check(item[field] == value, f"{tag}: incorrect {field} for chunk {item['chunk_index']}")


def metrics(order, relevant):
    ranks = [i for i, x in enumerate(order[:10], 1) if x in relevant]
    hits = sum(i <= 5 for i in ranks)
    return {"precision@5": hits / 5, "recall@5": hits / len(relevant),
            "recall@10": len(ranks) / len(relevant),
            "mrr@10": 1 / ranks[0] if ranks else 0.0}


def isolation_test():
    # Two PDFs with identical chunk numbers and distinct captions and locations.
    docs = []
    for key in ("A", "B"):
        texts = [f"4.2 Data\n\nTable 4.1: Sources {key}\n\nField Provider",
                 f"4.2 Data\n\nRoads {key}", "4.3 New section\n\nStop"]
        chunks = [dict(text=t, pages=[i+1], locations=[{"marker": key+str(i)}])
                  for i, t in enumerate(texts)]
        docs.append(dict(document_id=key, filename=key+".pdf", chunks=chunks))
    indexes = build_table_indexes(docs)
    ranked = [candidate(doc, 1) for doc in docs]
    for row in ranked:
        row["rerank_score"] = 0.75
    ranked.append(ranked[0].copy())
    before = deepcopy(ranked)
    out = expand_table_evidence(ranked, docs, indexes, final_k=5)
    check([(x["document_id"], x["chunk_index"]) for x in out] ==
          [("A", 0), ("A", 1), ("B", 0), ("B", 1)], "Isolation or deduplication failed")
    for doc, header, body in zip(docs, out[::2], out[1::2]):
        verify_source(header, doc, "synthetic")
        verify_source(body, doc, "synthetic")
        check(body["text"].startswith("Table 4.1: Sources " + doc["document_id"]),
              "Wrong document header")
        check(header["rerank_score"] is None and body["rerank_score"] == 0.75,
              "Sibling inherited a score or original score lost")
    check(ranked == before, "Expansion mutated candidates")
    print("PASS  Document isolation, deduplication, highlights and scores")


def main():
    chunks = read("sample_chunks.json")
    report = read("table_enrichment_comparison.json")
    original = deepcopy(chunks)
    check(len(chunks) == 147, "Expected the 147-chunk Sample.pdf export")
    check(all(c["chunk_index"] == i for i, c in enumerate(chunks)), "Chunk order changed")
    questions = report["details"]
    check(len(questions) == 75 and {q["id"] for q in questions} ==
          {f"Q{i:02}" for i in range(1, 76)}, "Expected Q01 through Q75 exactly once")
    doc = dict(document_id="sample", filename="Sample.pdf", chunks=chunks)
    indexes = build_table_indexes([doc])
    contexts = {"sample": build_context_index(chunks)}
    tables, membership = indexes["sample"]
    reference = report["detected_tables"]
    check(len(tables) == 4 and tables.keys() == reference.keys(),
          f"Table starts differ: found {list(tables)}, expected {list(reference)}")
    for key, table in reference.items():
        for field in ("table_number", "title", "header", "chunk_indices"):
            check(tables[key][field] == table[field], f"Table {key}: {field} differs")
        print("PASS  Table", table["table_number"], table["chunk_indices"])
    baseline = enrich_candidates([candidate(doc, i) for i in range(len(chunks))], contexts)
    snapshot = deepcopy(baseline)
    enriched = enrich_table_candidates(baseline, indexes)
    check(baseline == snapshot, "Header enrichment mutated candidates")
    check(ids(enriched) == list(range(len(chunks))), "Candidate order or length changed")
    check(enrich_table_candidates(enriched, indexes) == enriched, "Repeated header prefix")
    for i, row in enumerate(enriched):
        verify_source(row, doc, "header")
        expected = baseline[i]["text"]
        table = tables.get(membership.get(i))
        continuation = bool(table and i != table["chunk_indices"][0])
        if continuation:
            expected = "\n\n".join(filter(None, [table["caption"], table["header"], expected]))
        check(row["text"] == expected and row["table_header_enriched"] == continuation,
              f"Unexpected header text or flag at {i}")
    print("PASS  Header enrichment for all 147 chunks")
    results = []
    for q in questions:
        tag = q["id"]
        ref = q["configurations"][E]
        raw = q["configurations"][C]["raw_reranked_top_10"]
        check(raw == ref["raw_reranked_top_10"], f"{tag}: C/E raw ranking mismatch")
        pool = q["candidate_indices"]
        check(len(set(raw)) == 10 and set(raw) <= set(pool), f"{tag}: invalid top 10")
        # Only the first ten ranks were logged. Appending the remaining candidates
        # preserves pool membership. Expansion never removes a unique raw index.
        order = raw + [i for i in pool if i not in raw]
        ranked = [enriched[i].copy() for i in order]
        for k, field in [(5, "production_top_5"), (10, "retrieved_chunks")]:
            out = expand_table_evidence(ranked, [doc], indexes, contexts, final_k=k)
            check(ids(out) == ref[field], f"{tag}: expected {ref[field]}, got {ids(out)}")
            for item in out:
                verify_source(item, doc, tag)
                check(item["text"] == enriched[item["chunk_index"]]["text"],
                      f"{tag}: expanded text mismatch")
            if k == 5:
                extra = [x["chunk_index"] for x in out if x["outside_candidate_pool"]]
                check(extra == ref["additional_top5_chunks"], f"{tag}: incorrect extra evidence")
                if tag in ("Q04", "Q36", "Q72"):
                    needed = {130, 131, 132} if tag == "Q72" else {71, 72}
                    check(needed <= set(ids(out)), f"{tag}: incomplete table evidence")
                    print("PASS ", tag, "top 5", ids(out))
        scores = metrics(ids(out), set(q["relevant_chunks"]))
        for name, value in scores.items():
            check(isclose(value, ref["metrics"][name]), f"{tag}: {name} differs")
        results.append(scores)
    check(chunks == original, "Source chunks changed")
    print("PASS  75/75 top-5 and top-10 replays")
    summary = report["group_results"]["overall"]["results"][E]["metrics"]
    for name in results[0]:
        value = mean(row[name] for row in results)
        check(isclose(value, summary[name]), f"Overall {name} differs")
        print(f"{name:<14} {value:.4f}")
    isolation_test()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise SystemExit(f"VALIDATION FAILED: {exc}") from exc
