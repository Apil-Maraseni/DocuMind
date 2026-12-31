"""DocuMind single-document rank fusion experiment. No answer generation.

python -m evaluation.compare_rank_fusion
python -m evaluation.compare_rank_fusion --run --only Q36
python -m evaluation.compare_rank_fusion --run
"""
import argparse
import json
import pickle
import time
from fractions import Fraction
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local_answers"
WEIGHTS = range(0, 51, 10)  # hybrid weight in percent
DEPTH, FINAL = 40, 5


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def queries(only):
    data = read(ROOT / "paraphrase_dataset.json")
    ref = read(ROOT / "dataset_expanded.json")
    if data["document"] != ref["document"] or ref["document"].lower() != "sample.pdf":
        raise ValueError("Expected Sample.pdf in both datasets")
    originals = {q["id"]: q for q in ref["questions"]}
    groups = data["questions"]
    if len(groups) != 15 or len({q["id"] for q in groups}) != 15:
        raise ValueError("Expected 15 unique groups")
    seen, output = set(), []
    for group in groups:
        key = group["id"]
        original = originals[key]
        gold = sorted(set(group["relevant_chunks"]))
        if (not gold or gold != sorted(original["relevant_chunks"])
                or group["question"] != original["question"]
                or len(group["paraphrases"]) != 3
                or any(type(i) is not int or not 0 <= i < 147 for i in gold)):
            raise ValueError(f"Invalid group {key}")
        for variant, query in enumerate([group["question"], *group["paraphrases"]]):
            normalized = " ".join(query.casefold().split())
            if not normalized or normalized in seen:
                raise ValueError(f"Empty or duplicate query in {key}")
            seen.add(normalized)
            if only is None or only == key:
                output.append(dict(id=key, variant=variant, query=query, gold=gold))
    if not output:
        raise ValueError("Unknown --only ID")
    return output


def load_document(folder, wanted):
    # Pickles can execute code. Use only locally generated, trusted files.
    matches = []
    for path in sorted(folder.glob("*.pkl")):
        with path.open("rb") as f:
            doc = pickle.load(f)
        if (isinstance(doc, dict) and str(doc.get("filename")).lower() == "sample.pdf"
                and len(doc["chunks"]) == 147 and doc.get("document_id")
                and (not wanted or wanted == doc["document_id"])):
            matches.append(doc)
    if len(matches) != 1:
        ids = [d["document_id"] for d in matches]
        raise SystemExit(f"Expected one 147-chunk Sample.pdf. Matches {ids}. Use --document-id.")
    return matches[0]


def indices(items):
    return [int(item["chunk_index"]) for item in items]


def ranks(order, gold):
    positions = {i: n for n, i in enumerate(order, 1)}
    return {str(i): positions.get(i) for i in gold}


def recall(order, gold):
    return len(set(order).intersection(gold)) / len(gold)


def fuse(ranked, hybrid_rank, weight, k):
    if weight == 0:
        return [dict(item) for item in ranked]
    # Exact arithmetic makes mathematical ties stable in cross-encoder order.
    # Multiplying both terms by 100 leaves the ranking unchanged.
    def score(pair):
        pos, item = pair
        h = hybrid_rank[int(item["chunk_index"])]
        return Fraction(weight, k + h) + Fraction(100 - weight, k + pos)
    pairs = sorted(enumerate(ranked, 1), key=score, reverse=True)
    return [dict(item) for _, item in pairs]


def evaluate(row, doc, model, ranker, b, k):
    text, gold = row["query"], row["gold"]
    pool = b.retrieve_candidates(text, [doc], model)
    hybrid = indices(pool)
    if len(set(hybrid)) != len(hybrid) or not 0 < len(hybrid) <= DEPTH:
        raise ValueError("Unexpected candidate pool")
    positions = {i: n for n, i in enumerate(hybrid, 1)}
    enriched = b.enrich_candidates(pool, b.context_indexes)
    enriched = b.enrich_table_candidates(enriched, b.table_indexes)
    ranked = b.rerank_candidates(text, enriched, ranker)
    if sorted(indices(ranked)) != sorted(hybrid):
        raise ValueError("Candidate pool changed during enrichment or reranking")
    results = {}
    for w in WEIGHTS:
        order = fuse(ranked, positions, w, k)
        before = indices(order)
        final = b.expand_table_evidence(
            ranked_candidates=order, selected_documents=[doc],
            table_indexes=b.table_indexes, context_indexes=b.context_indexes,
            final_k=FINAL)
        top = indices(final)
        if len(set(top)) != len(top) or len(top) > FINAL:
            raise ValueError("Unexpected Strategy E output")
        results[str(w)] = dict(
            top5=top, pre_expansion_top10=before[:10],
            fused_ranks=ranks(before, gold), final_ranks=ranks(top, gold),
            pre_recall5=recall(before[:5], gold), recall5=recall(top, gold),
            rr10=next((1/n for n,i in enumerate(before[:10],1) if i in gold), 0.0),
            precision5=len(set(top).intersection(gold))/5,
            delta_recall5=recall(top, gold)-results["0"]["recall5"] if w else 0.0)
    return dict(**row, hybrid_order=hybrid, rerank_order=indices(ranked),
                candidate_recall=recall(hybrid, gold), candidate_ranks=ranks(hybrid,gold),
                strategies=results)


def label(row):
    return row["id"] + ("-P" + str(row["variant"]) if row["variant"] else "-original")


def summarize(rows):
    summary = {}
    for name, subset in [
        ("original", [r for r in rows if not r["variant"]]),
        ("paraphrase", [r for r in rows if r["variant"]]),
        ("overall", rows),
    ]:
        candidate = mean(r["candidate_recall"] for r in subset)
        print(f"\n{name} ({len(subset)}) | Candidate recall {candidate:.4f}")
        print("Hybrid   P@5   PreR@5   R@5    PreMRR@10   Full   Miss   Better   Worse")
        summary[name] = dict(n=len(subset), candidate_recall=candidate, weights={})
        for w in WEIGHTS:
            items = [r["strategies"][str(w)] for r in subset]
            metrics = {key:mean(x[key] for x in items)
                       for key in ("precision5","pre_recall5","recall5","rr10")}
            metrics["full"] = sum(x["recall5"] == 1 for x in items)
            metrics["miss"] = sum(x["recall5"] == 0 for x in items)
            for key, sign in (("better",1),("worse",-1)):
                metrics[key] = [label(r) for r,x in zip(subset,items)
                                if sign*x["delta_recall5"] > 0]
            summary[name]["weights"][str(w)] = metrics
            print(f"{w:3}%   {metrics['precision5']:.4f}  {metrics['pre_recall5']:.4f}  "
                  f"{metrics['recall5']:.4f}    {metrics['rr10']:.4f}    "
                  f"{metrics['full']:3}    {metrics['miss']:3}     "
                  f"{len(metrics['better']):3}     {len(metrics['worse']):3}")
    return summary


def check_previous(rows):
    path = LOCAL / "paraphrase_ALL.json"
    if not path.exists():
        print("Previous baseline unavailable. Using current 0% as reference.")
        return None
    old = {(r["id"],r["variant"]):r for r in read(path)["details"]}
    changed = []
    for r in rows:
        prev = old.get((r["id"],r["variant"]))
        base = r["strategies"]["0"]
        if (not prev or prev["query"] != r["query"] or prev["top5"] != base["top5"]
                or prev["candidate_ranks"] != r["candidate_ranks"]
                or prev["rerank_ranks"] != base["fused_ranks"]):
            changed.append(label(r))
    print("Prior baseline differences:", changed or "none")
    return changed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true", help="Load models and run retrieval")
    p.add_argument("--only", type=str.upper, help="Run one group, e.g. Q36")
    p.add_argument("--document-id")
    p.add_argument("--k", type=int, default=60, help="RRF smoothing constant")
    args = p.parse_args()
    if args.k < 0:
        p.error("--k must be nonnegative")
    selected = queries(args.only)
    print(f"Validated dataset. Selected {len(selected)} queries, {len(WEIGHTS)} weights, k={args.k}.")
    if not args.run:
        print("Validation only. Add --run to evaluate.")
        return
    from backend import main as b
    if (b.CANDIDATE_K,b.FINAL_K) != (DEPTH,FINAL) or not (
            b.ENABLE_CONTEXT_ENRICHMENT and b.ENABLE_TABLE_ENRICHMENT):
        raise SystemExit("Expected depth 40, top 5, context and table enrichment enabled")
    doc = load_document(b.DOCUMENTS_DIR,args.document_id)
    b.register_document(doc)
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)
    rows = []
    start = time.perf_counter()
    for n,q in enumerate(selected,1):
        r = evaluate(q,doc,model,ranker,b,args.k)
        rows.append(r)
        scores = " ".join(f"{w}%={r['strategies'][str(w)]['recall5']:.2f}" for w in WEIGHTS)
        print(f"[{n}/{len(selected)}] {label(q)} {scores}",flush=True)
        if args.only:
            print("Hybrid ranks",r["candidate_ranks"])
            for w,x in r["strategies"].items():
                print(f"  {w}% ranks {x['fused_ranks']} -> {x['top5']}")
    elapsed = time.perf_counter()-start
    changed = check_previous(rows)
    summary = summarize(rows)
    report = dict(document=doc["filename"], depth=DEPTH, final_k=FINAL,
                  rrf_k=args.k, hybrid_weights_percent=list(WEIGHTS),
                  reranker=b.RERANKER_NAME, elapsed_seconds=elapsed,
                  baseline_differences=changed, summary=summary, details=rows)
    LOCAL.mkdir(exist_ok=True)
    dest = LOCAL / f"rank_fusion_{args.only or 'ALL'}_k{args.k}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    tmp.replace(dest)
    print("Saved",dest)


if __name__ == "__main__":
    main()
