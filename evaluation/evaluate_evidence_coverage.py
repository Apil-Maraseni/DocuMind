"""Evaluate evidence sufficiency for DocuMind v2. No answer generation.
Default: validate and preview. --run: reuse matching depth-50 rankings.
--run --fresh: recompute all selected queries with the current backend.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local_answers"
Q20 = [
    "Which inputs mattered most for XGBoost in the SHAP results in Section 6.1.7?",
    "In Section 6.1.7, what does the SHAP summary plot identify as the leading XGBoost predictors?",
    "According to Section 6.1.7, which features had the strongest influence on XGBoost predictions in the SHAP analysis?",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_ids(ids, size=None):
    if (not isinstance(ids, list) or (size is not None and len(ids) != size)
            or any(type(i) is not int or not 0 <= i < 147 for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError(f"Invalid chunk IDs {ids}")


def build_queries():
    data = read(ROOT / "dataset_v2.json")
    variants = read(ROOT / "paraphrase_dataset.json")
    if (data["version"] != 2 or data["document"].lower() != "sample.pdf"
            or data["document"] != variants["document"]):
        raise ValueError("Expected matching Sample.pdf v2 inputs")
    groups = {g["id"]:g for g in variants["questions"]}
    ids = {q["id"] for q in data["questions"]}
    if (len(data["questions"]) != 75 or ids != {f"Q{i:02}" for i in range(1,76)}
            or len(groups) != 15 or len(variants["questions"]) != 15
            or not groups.keys() <= ids or "Q20" not in groups):
        raise ValueError("Expected 75 originals and 15 matching paraphrase groups")
    rows, seen = [], set()
    for q in data["questions"]:
        key = q["id"]
        sets, support = q["evidence_sets"], q.get("supporting_chunks", [])
        if not sets or not all(sets):
            raise ValueError(f"Missing evidence for {key}")
        for group in sets:
            check_ids(group)
        check_ids(support)
        if set(support).intersection(set().union(*sets)):
            raise ValueError(f"Overlapping supporting labels for {key}")
        texts = [q["question"]]
        if key == "Q20":
            texts.extend(Q20)
        elif key in groups:
            group = groups[key]
            if group["question"] != q["question"] or len(group["paraphrases"]) != 3:
                raise ValueError(f"Stale paraphrases for {key}")
            texts.extend(group["paraphrases"])
        for n, text in enumerate(texts):
            normalized = " ".join(text.lower().split())
            if not normalized or normalized in seen:
                raise ValueError(f"Empty or duplicate question for {key}")
            seen.add(normalized)
            rows.append(dict(id=key, variant=n, label=key+(f"-P{n}" if n else "-original"),
                             query=text, evidence_sets=sets, supporting_chunks=support,
                             reviewed_rule=q.get("reviewed_rule",False)))
    return rows


def score(top, sets, support):
    """Completion rank is the earliest prefix containing one entire sufficient set."""
    check_ids(top, 5)
    rank = {i:n for n,i in enumerate(top,1)}
    complete = [g for g in sets if all(i in rank for i in g)]
    first = min((max(rank[i] for i in g) for g in complete), default=None)
    fraction = max(len(set(g).intersection(top))/len(g) for g in sets)
    supporting_hits = sorted(set(support).intersection(top))
    status = "complete" if complete else ("partial" if fraction or supporting_hits else "missing")
    return dict(status=status, completion_rank=first, reciprocal_completion_rank=1/first if first else 0,
                best_set_coverage=fraction, supporting_hits=supporting_hits,
                missing_by_set=[sorted(set(g)-set(top)) for g in sets])


def previous():
    path = LOCAL / "depth_robustness_ALL.json"
    if not path.exists():
        return {}
    data = read(path)
    if data.get("strategy") != "G" or 50 not in data.get("depths",[]):
        raise ValueError("Expected a Strategy G depth-50 report. Use --fresh to bypass.")
    cache = {}
    for r in data["details"]:
        key = (r["id"],r["variant"],r["query"])
        if key in cache:
            raise ValueError("Duplicate cached query")
        top = r["depths"]["50"]["top5"]
        check_ids(top,5)
        cache[key] = top
    return cache


def make_retriever(document_id):
    from backend import main as b
    from evaluation.compare_table_budget import select_document
    from src.table_enricher import MAX_EXPANDED_CHUNKS_PER_TABLE
    if ((b.CANDIDATE_K,b.FINAL_K,MAX_EXPANDED_CHUNKS_PER_TABLE) != (50,5,3)
            or not b.ENABLE_TABLE_ENRICHMENT or not b.ENABLE_CONTEXT_ENRICHMENT):
        raise SystemExit("Expected depth 50, top 5, context enrichment and Strategy G")
    doc = select_document(b.DOCUMENTS_DIR, document_id)
    b.register_document(doc)
    model = b.load_embedding_model()
    reranker = b.CrossEncoder(b.RERANKER_NAME)

    def retrieve(text):
        pool = b.retrieve_candidates(text,[doc],model)
        enriched = b.enrich_candidates(pool,b.context_indexes)
        enriched = b.enrich_table_candidates(enriched,b.table_indexes)
        ranked = b.rerank_candidates(text,enriched,reranker)
        final = b.expand_table_evidence(ranked_candidates=ranked, selected_documents=[doc],
                    table_indexes=b.table_indexes, context_indexes=b.context_indexes, final_k=5)
        return [int(c["chunk_index"]) for c in final]
    return retrieve


def summarize(details):
    summary = {}
    for name, group in [
        ("originals",[r for r in details if not r["variant"]]),
        ("paraphrases",[r for r in details if r["variant"]]),
        ("overall",details),
    ]:
        if not group:
            continue
        counts = {s:sum(r["status"]==s for r in group) for s in ("complete","partial","missing")}
        rates = {s:count/len(group) for s,count in counts.items()}
        mrr = mean(r["reciprocal_completion_rank"] for r in group)
        summary[name] = dict(n=len(group),counts=counts,rates=rates,
                             mean_reciprocal_completion_rank_at_5=mrr,
                             mean_best_set_coverage=mean(r["best_set_coverage"] for r in group))
        print(name, len(group), " | ".join(f"{s} {counts[s]} ({rates[s]:.2%})" for s in counts),
              f"| completion MRR@5 {mrr:.4f}")
    for status in ("partial","missing"):
        print(status, [r["label"] for r in details if r["status"]==status])
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",action="store_true")
    p.add_argument("--fresh",action="store_true")
    p.add_argument("--only",type=str.upper)
    p.add_argument("--document-id",help="Explicit document selection forces fresh retrieval")
    args = p.parse_args()
    rows = [r for r in build_queries() if not args.only or r["id"]==args.only]
    if not rows:
        p.error("Unknown original ID")
    fresh = args.fresh or bool(args.document_id)
    cache = {} if fresh else previous()
    for r in rows:
        key = (r["id"],r["variant"],r["query"])
        if r["id"] != "Q20" and key in cache:
            r["top5"] = cache[key]
    pending = [r for r in rows if "top5" not in r]
    print(f"Selected {len(rows)} | reusable {len(rows)-len(pending)} | live {len(pending)}")
    if len(pending)<=10:
        for r in pending:
            print(r["label"],r["query"])
    if not args.run:
        print("Preview only. Add --run to evaluate.")
        return
    retrieve = make_retriever(args.document_id) if pending else None
    for n,r in enumerate(rows,1):
        r["origin"] = "cached" if "top5" in r else "live"
        if r["origin"]=="live":
            print(f"[{n}/{len(rows)}] Retrieving {r['label']}",flush=True)
            r["top5"] = retrieve(r["query"])
        r.update(score(r["top5"],r["evidence_sets"],r["supporting_chunks"]))
        if args.only or r["id"]=="Q20":
            print(r["label"],r["top5"],r["status"])
    report = dict(dataset="dataset_v2.json",strategy="G",depth=50,final_k=5,
                  reused=len(rows)-len(pending),live=len(pending),
                  summary=summarize(rows),details=rows)
    LOCAL.mkdir(exist_ok=True)
    suffix = "_fresh" if fresh else ""
    dest = LOCAL/f"evidence_coverage_{args.only or 'ALL'}{suffix}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    tmp.replace(dest)
    print("Saved",dest)


if __name__=="__main__":
    main()
