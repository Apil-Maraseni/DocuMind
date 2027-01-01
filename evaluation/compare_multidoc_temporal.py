"""Offline M02 experiment. No answer generation or backend edits.

Run from the DocuMind root with python -m evaluation.compare_multidoc_temporal --run
"""
import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from evaluation import diagnose_multidoc as diag
from src.temporal_reranker import apply_temporal_reranking, intent, normalize

ROOT = diag.LOCAL
PILOT = ROOT / "multidoc_pilot_5f12c1873b2e.json"
POLICIES = {"strict": 5, "majority": 3}
FLAGS = ("table_expanded", "table_reconstructed", "outside_candidate_pool", "temporal_promoted")
identity = diag.identity


def ids(items):
    return [identity(c) for c in items]


def propose(question, ranked, baseline, docs, expand, minimum):
    """Only replace slot five with evidence from its own document."""
    def keep(reason):
        return list(baseline), reason

    if len(docs) < 2 or len(baseline) != 5:
        return keep("single document or short result")
    if not intent(normalize(question)):
        return keep("no temporal intent")
    if ids(baseline) != ids(ranked[:5]) or any(
            c.get(flag) for c in baseline + ranked[:5] for flag in FLAGS):
        return keep("protected ranking")
    uid = baseline[4]["document_id"]
    counts = Counter(c["document_id"] for c in baseline)
    if counts[uid] < minimum:
        return keep("insufficient support for fifth document")
    doc = next(d for d in docs if d["document_id"] == uid)
    local = [c for c in ranked if c["document_id"] == uid]
    if len(local) <= 5:
        return keep("short local pool")
    local_top = expand(local, [doc])
    adjusted = apply_temporal_reranking(question, local, local_top, [doc])
    if len(adjusted) != 5 or not adjusted[-1].get("temporal_promoted"):
        return keep("no local Strategy B promotion")
    item = adjusted[-1]
    if identity(item) in ids(baseline) or item["document_id"] != uid:
        return keep("duplicate or foreign proposal")
    # Strategy B records local ranks. Also record the global replacement.
    replacement = dict(item, temporal_replaced_chunk_index=baseline[4]["chunk_index"],
                       experiment_global_rank=ids(ranked).index(identity(item)) + 1)
    return baseline[:4] + [replacement], "promoted"


def self_test():
    q = "What was December unemployment and did it change from November?"
    docs = [dict(document_id=k, chunks=[dict(text="Unrelated.") for _ in range(9)])
            for k in "xy"]
    docs[0]["chunks"][6]["text"] = "The unemployment rate was unchanged at 3.7 percent in December."
    def c(k, i):
        return dict(document_id=k, chunk_index=i, text="enriched", pages=[1])
    x = [c("x", i) for i in range(9)]
    y = [c("y", i) for i in range(2)]
    def test(ranked, limit, question=q, selected=docs):
        return propose(question, ranked, ranked[:5], selected, lambda r, d: r[:5], limit)[0]
    diag.require(ids(test(x+y, 5)) == ids(x[:4]+[x[6]]), "Strict promotion failed")
    mixed = x[:2]+y+x[2:]
    diag.require(ids(test(mixed, 5)) == ids(mixed[:5]), "Strict mixed guard failed")
    diag.require(ids(test(mixed, 3)) == ids(mixed[:4]+[x[6]]), "Majority promotion failed")
    protected = [dict(x[0], table_expanded=True)] + x[1:] + y
    for r in (protected, x[:4]+y+x[4:], x[:3]):
        diag.require(test(r, 3) == r[:5], "Protected result changed")
    diag.require(test(x, 3, selected=docs[:1]) == x[:5], "Single document changed")
    diag.require(test(x+y, 3, "What is unemployment?") == x[:5], "Non-temporal changed")
    diag.require(not any(i.get("temporal_promoted") for i in x), "Input mutated")
    print("Synthetic policy checks passed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=PILOT)
    p.add_argument("--doc-id", action="append", default=[], metavar="CODE=UUID")
    p.add_argument("--stress", action="store_true", help="Also vary M02 document order and distractors")
    mode = p.add_mutually_exclusive_group()
    for name in ("check", "self-test", "run"):
        mode.add_argument("--"+name, action="store_true")
    args = p.parse_args()
    self_test()
    if args.self_test:
        return
    saved = json.loads(args.pilot.read_text(encoding="utf-8-sig"))
    rows = {r["id"]: r for r in saved["details"]}
    keys = [f"M{i:02}" for i in range(1, 8)]
    diag.require(all(k in rows for k in keys), "Expected all seven pilot rows")
    diag.require(rows["M01"]["question"] == rows["M02"]["question"] and
                 rows["M01"]["selection"] == ["E"] and rows["M02"]["selection"] == ["E","C"],
                 "Unexpected M01/M02 pair")
    print("Pilot verified. Seven saved cases.", "Extra M02 variants enabled." if args.stress else "")
    if not args.run:
        return

    from backend import main as b
    config = saved["settings"]["retrieval"]
    diag.require(b.health_check()["retrieval"] == config and b.FINAL_K == 5, "Backend config drift")
    diag.FILES["O"] = "cpu-sched.pdf"
    docs = diag.load_docs(b, sorted({k for r in rows.values() for k in r["selection"]}),
                          dict(x.split("=", 1) for x in args.doc_id))
    codes = {d["document_id"]: k for k, d in docs.items()}
    # Scoring only. No evidence IDs or document labels enter propose().
    anchors = diag.anchors("E", docs["E"])
    diag.require(3 in anchors, "Reference E:3 changed. Inspect employment document.")
    print("Employment anchors", anchors)
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)

    def tags(items):
        return [f"{codes[c['document_id']]}:{c['chunk_index']}" for c in items]

    def expand(ranked, selected):
        return b.expand_table_evidence(ranked_candidates=ranked, selected_documents=selected,
            table_indexes=b.table_indexes, context_indexes=b.context_indexes, final_k=5)

    def describe(items):
        final = b.append_reconstructed_evidence(items, b.reconstruction_indexes,
                                                max_extra_chars=b.MAX_EXTRA_CHARS)
        return [[codes[c["document_id"]], int(c["chunk_index"]), list(c["pages"]),
                 bool(c.get("table_reconstructed")), bool(c.get("temporal_promoted"))] for c in final]

    plan = [(k, rows[k]["selection"]) for k in keys]
    if args.stress:
        plan.extend(("M02_"+s, list(s)) for s in ("CE","EA","EO","ES","ECASO","OSACE"))
    details, drift, failures = [], [], []
    for key, selection in plan:
        target = key.startswith("M02")
        row = rows["M02" if target else key]
        q = row["question"]
        selected = [docs[k] for k in selection]
        pool = b.retrieve_candidates(q, selected, model)
        pool = b.enrich_candidates(pool, b.context_indexes)
        pool = b.enrich_table_candidates(pool, b.table_indexes)
        ranked = b.rerank_candidates(q, pool, ranker)
        base = b.apply_temporal_reranking(q, ranked, expand(ranked, selected), selected)
        signature = describe(base)
        if key in keys:
            expected = [[s["doc"], s["chunk"], s["pages"], s["reconstructed"], s["promoted"]]
                        for s in row["sources"]]
            if signature != expected:
                drift.append(key)
        record = dict(id=key, selection=selection, question=q, policies={})
        if target:
            record["employment_local_top15"] = [t for t in tags(ranked) if t.startswith("E:")][:15]
            record["global_top20"] = tags(ranked[:20])
        for policy, limit in {"baseline": None, **POLICIES}.items():
            items, reason = (base, "production") if limit is None else propose(
                q, ranked, base, selected, expand, limit)
            sig = describe(items)
            changed = sig != signature
            checks = (ids(items[:4]) == ids(base[:4]) and
                      len(set(ids(items))) == len(items) == len(base) and
                      [i[0] for i in sig] == [i[0] for i in signature] and
                      sig[5:] == signature[5:] and
                      all(i[0] in selection for i in sig))
            if not checks or (changed and not target):
                failures.append([key, policy, "invariant or control changed"])
            hits = [t for t in tags(items) if t in {f"E:{i}" for i in anchors}]
            record["policies"][policy] = dict(top5=tags(items), sources=sig, changed=changed,
                reason=reason, employment_hits=hits if target or key=="M01" else None,
                contains_E3="E:3" in tags(items) if target or key=="M01" else None,
                promoted_global_rank=items[-1].get("experiment_global_rank") if items else None)
        details.append(record)
        print(key, " | ".join(f"{k} {v['top5']}" for k,v in record["policies"].items()))
    summary = {}
    for policy in ("baseline", *POLICIES):
        summary[policy] = dict(
            M02_E3=next(r["policies"][policy]["contains_E3"] for r in details if r["id"]=="M02"),
            changed=[r["id"] for r in details if r["policies"][policy]["changed"]],
            stress_E3_hits=sum(r["policies"][policy]["contains_E3"] for r in details
                               if r["id"].startswith("M02_")), stress_total=len(plan)-7)
    out = ROOT / ("multidoc_temporal_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".json")
    report = dict(summary=summary, replay_drift=drift, failures=failures, config=config,
                  pilot=args.pilot.name, details=details, thresholds=POLICIES,
                  note="Retrieval only. Stress cases repeat M02 with different document selections.")
    ROOT.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2), "\nSaved", out)
    if drift or failures:
        raise SystemExit(f"Inspect before interpreting. Drift {drift}, failures {failures}")
    print("Replay and control checks passed. Check M02_E3 for retrieval success.")


if __name__ == "__main__":
    main()
