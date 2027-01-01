"""Replay DocuMind retrieval locally without calling /ask or generating answers.

Run from the project root with python -m evaluation.diagnose_unseen_failures.
Only use trusted, locally created DocuMind pickle files.
"""
import argparse
import json
import pickle
from datetime import datetime
from pathlib import Path
from uuid import UUID

LOCAL = Path(__file__).resolve().parent / ".local_answers" / "unseen_v1"
CASES = ("AI03", "AI11", "BLS02", "BLS09", "BLS11")
CONTROLS = {"AI11": "AI07", "BLS02": "BLS13", "BLS09": "BLS10", "BLS11": "BLS10"}


def read_cases(path, selected):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate question IDs")
    for key in selected:
        row = indexed[key]
        uid = row["document_id"]
        if str(UUID(uid)) != uid:
            raise ValueError(f"Invalid document ID for {key}")
        if not row["pages"] or not row["sources"]:
            raise ValueError(f"Missing expected pages or saved sources for {key}")
        for source in row["sources"]:
            if source.get("document_id") not in (None, uid):
                raise ValueError(f"Unexpected document for {key}")
        print(key, "expected pages", row["pages"], "saved", ids(row["sources"]))
    return indexed


def ids(items):
    return [int(item["chunk_index"]) for item in items]


def load_document(b, row):
    uid = row["document_id"]
    path = b.DOCUMENTS_DIR / f"{uid}.pkl"
    if not path.is_file():
        raise SystemExit(f"Missing original document cache: {path}")
    with path.open("rb") as stream:
        doc = pickle.load(stream)
    if doc["document_id"] != uid or len(doc["chunks"]) != len(doc["embeddings"]):
        raise ValueError(f"Document cache mismatch: {path}")
    if any(s.get("filename", doc["filename"]) != doc["filename"] for s in row["sources"]):
        raise ValueError(f"Filename mismatch: {path}")
    b.register_document(doc)
    return doc


def replay(b, doc, question, model, ranker):
    pool = b.retrieve_candidates(question, [doc], model)
    if b.ENABLE_CONTEXT_ENRICHMENT:
        pool = b.enrich_candidates(pool, b.context_indexes)
    if b.ENABLE_TABLE_ENRICHMENT:
        pool = b.enrich_table_candidates(pool, b.table_indexes)
    ranked = b.rerank_candidates(question, pool, ranker)
    final = ranked[:b.FINAL_K]
    if b.ENABLE_TABLE_ENRICHMENT:
        final = b.expand_table_evidence(
            ranked_candidates=ranked,
            selected_documents=[doc],
            table_indexes=b.table_indexes,
            context_indexes=b.context_indexes if b.ENABLE_CONTEXT_ENRICHMENT else None,
            final_k=b.FINAL_K,
        )
    return pool, ranked, final


def diagnostic(row, control, doc, pool, ranked, final):
    expected = set(row["pages"])
    saved = ids(row["sources"])
    groups = {"hybrid": ids(pool), "reranked": ids(ranked),
              "final": ids(final), "saved": saved}
    if control and control["document_id"] == row["document_id"]:
        groups["control"] = ids(control["sources"])
    positions = {name: {i: n for n, i in enumerate(seq, 1)}
                 for name, seq in groups.items()}
    by_index = {int(c["chunk_index"]): c for c in ranked}
    delivered = {int(c["chunk_index"]): c for c in final}
    chunks = doc["chunks"]
    targets = {i for i, c in enumerate(chunks) if expected.intersection(c["pages"])}
    details = []
    for i in sorted(targets | set(saved) | set(delivered) | set(groups.get("control", []))):
        raw = chunks[i]
        candidate = by_index.get(i, {})
        sent = delivered.get(i, {})
        details.append(dict(
            chunk_index=i, pages=raw["pages"], expected_page_overlap=i in targets,
            ranks={name: pos.get(i) for name, pos in positions.items()},
            scores={k: candidate.get(k) for k in ("rrf_score", "cosine_similarity", "rerank_score")},
            original_text=raw["text"], reranker_text=candidate.get("text"),
            replayed_generation_text=sent.get("text"),
            table_header_enriched=bool(candidate.get("table_header_enriched")),
            table_expanded=bool(sent.get("table_expanded")),
            outside_candidate_pool=i in delivered and i not in positions["hybrid"],
        ))
    hits = {name: [i for i in seq if i in targets] for name, seq in groups.items()}
    matches = saved == groups["final"] and all(
        list(a["pages"]) == list(b["pages"]) for a, b in zip(row["sources"], final)
    )
    if not matches:
        status = "Replay differs from baseline. Inspect saved and replayed sources separately."
    elif not targets:
        status = "No indexed chunk on expected pages. Check extraction and page numbering."
    elif hits["final"]:
        status = "Expected page reached final context. Check actual text, layout and answer."
    elif not hits["hybrid"]:
        status = "Expected page absent from hybrid candidates and final context."
    elif targets.intersection(groups["reranked"][:len(final)]):
        status = "Expected page dropped during final selection."
    else:
        status = "Expected page in pool but below reranker cutoff and absent from final context."
    return dict(id=row["id"], question=row["question"], reference=row["reference"],
                answer=row["answer"], filename=doc["filename"], document_id=row["document_id"],
                expected_pages=row["pages"], baseline_match=matches, rankings=groups,
                expected_page_hits=hits, page_diagnostic=status, chunks=details,
                comparison_question=control["id"] if "control" in groups else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=LOCAL / "ALL_full.json")
    parser.add_argument("--only", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--check", action="store_true", help="Validate saved inputs only")
    args = parser.parse_args()
    rows = read_cases(args.baseline, args.only)
    if args.check:
        return

    from backend import main as b

    docs = {}
    for key in args.only:
        row = rows[key]
        uid = row["document_id"]
        if uid not in docs:
            docs[uid] = load_document(b, row)
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)
    results = []
    for key in args.only:
        row = rows[key]
        doc = docs[row["document_id"]]
        stages = replay(b, doc, row["question"], model, ranker)
        result = diagnostic(row, rows.get(CONTROLS.get(key)), doc, *stages)
        results.append(result)
        print("\n", key, "baseline match", result["baseline_match"])
        print(result["page_diagnostic"])
        print("Expected-page chunks | hybrid / reranked / final")
        for item in result["chunks"]:
            if item["expected_page_overlap"]:
                ranks = item["ranks"]
                print(item["chunk_index"], *(ranks[n] or "-" for n in ("hybrid","reranked","final")))
    report = dict(candidate_k=b.CANDIDATE_K, final_k=b.FINAL_K, reranker=b.RERANKER_NAME,
                  context_enabled=b.ENABLE_CONTEXT_ENRICHMENT, tables_enabled=b.ENABLE_TABLE_ENRICHMENT,
                  note="Page overlap is a proxy. Replayed text is reconstructed from current local files.",
                  results=results)
    LOCAL.mkdir(parents=True, exist_ok=True)
    output = LOCAL / datetime.now().strftime("diagnostics_%Y%m%d_%H%M%S_%f.json")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print("Saved", output)


if __name__ == "__main__":
    main()
