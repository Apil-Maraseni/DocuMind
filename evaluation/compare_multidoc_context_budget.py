"""Offline context-budget study. No /ask or Gemini calls.
Requires evaluation/diagnose_multidoc.py and trusted local DocuMind caches.
Run python -m evaluation.compare_multidoc_context_budget --check or --run.
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

from evaluation import diagnose_multidoc as diag

LOCAL = diag.LOCAL
KEYS = ("M01", "M02", "M03", "M04", "M05")
COMPOUND = ("M03", "M05")
POLICIES = {
    "baseline": "Original query, production top 5",
    "A": "Original query, top 10 before any optional reconstruction",
    "B": "Manual split, first 3 per part",
    "C": "Manual split, first 4 per part",
    "D": "Manual split, first 5 per part",
    "E": "Manual split, keep top 2 per part, prune near-duplicate tails",
}
REQUIRED = {"M01":"E", "M02":"E", "M03":"EC", "M04":"O", "M05":"AS"}
THRESHOLD = 0.65


def read(path):
    if not path.exists():
        raise SystemExit(f"File missing: {path}. Supply --pilot or --diagnostics.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs(args):
    pilot, old = read(args.pilot), read(args.diagnostics)
    require(pilot["settings"]["retrieval"] == old["config"], "Different saved settings")
    rows = {r["id"]:r for r in pilot["details"]}
    traces = {r["id"]:r for r in old["results"]}
    gold = dict(old["known_chunks"], O=[7])
    for key in KEYS:
        row = rows[key]
        require(all(gold.get(k) for k in REQUIRED[key]), key+" unresolved evidence")
        require(set(REQUIRED[key]) <= set(row["selection"]), key+" missing document")
        if key in diag.PARTS:
            ref = traces[key]
            require(ref["pilot_match"] and ref["original"]["query"] == row["question"],
                    key+" incompatible pilot and diagnostics")
            if key in COMPOUND:
                require(len(ref["subquestions"]) == 2, key+" missing split queries")
    return rows, traces, gold, old["config"]


def unique(items):
    seen, out = set(), []
    for c in items:
        ident = diag.identity(c)
        if ident not in seen:
            out.append(c)
            seen.add(ident)
    return out


def words(c):
    return set(re.findall(r"\w+", c["text"].casefold()))


def similarity(a,b):
    return len(a & b) / max(1, len(a | b))


def combine(parts, policy):
    # Order by round, then subquestion. Protect two leading results per part.
    depth = {"B":3,"C":4,"D":5,"E":5}[policy]
    raw = [part[i] for i in range(depth) for part in parts if i < len(part)]
    filtered = unique(raw)
    kept, dropped = [], []
    if policy == "E":
        protected = {diag.identity(c) for p in parts for c in p[:2]}
        for c in filtered:
            if (diag.identity(c) not in protected and
                    any(similarity(words(c),words(k)) >= THRESHOLD for k in kept)):
                dropped.append(c)
            else:
                kept.append(c)
    else:
        kept = filtered
    return kept, len(raw)-len(filtered), dropped


def check_saved(traces,gold):
    # No models. Only fixed-budget outcomes can be inferred from saved IDs.
    for key in COMPOUND:
        parts = [[dict(document_id=s.split(":")[0],chunk_index=int(s.split(":")[1]))
                  for s in sub["top5"]] for sub in traces[key]["subquestions"]]
        for policy in "BCD":
            merged,_,_=combine(parts,policy)
            hits=[k for k in REQUIRED[key] if any(c["document_id"]==k and
                  c["chunk_index"] in gold[k] for c in merged)]
            print(key,policy,"known evidence",len(hits),"/ 2","chunks",len(merged))
    a = dict(document_id="a",chunk_index=0,text="sample")
    b = dict(a,document_id="b")
    require(len(unique([a,b,a]))==2,"Cross-document identity test failed")
    test = [dict(a,chunk_index=i) for i in range(5)]
    kept,n,removed = combine([test,[b,a]],"E")
    require((len(kept),n,len(removed))==(3,1,3),"Adaptive merge check failed")


def run(args,rows,traces,gold,config):
    from backend import main as b
    require(b.health_check()["retrieval"]==config,"Backend differs from pilot")
    # This table is local to this CLI process. Include the OS chapter for M04.
    diag.FILES["O"]="cpu-sched.pdf"
    docs=diag.load_docs(b,sorted({k for key in KEYS for k in rows[key]["selection"]}),
                        dict(x.split("=",1) for x in args.doc_id))
    codes={doc["document_id"]:code for code,doc in docs.items()}
    for code,doc in docs.items():
        if code!="O":
            require(diag.anchors(code,doc)==gold[code],code+" reference chunks changed")
    require("110" in docs["O"]["chunks"][7]["text"],"Check OS reference chunk 7")
    model=b.load_embedding_model()
    ranker=b.CrossEncoder(b.RERANKER_NAME)
    model.encode(["warmup"],convert_to_numpy=True)
    ranker.predict([["warmup","example"]])

    def tag(c):
        return f"{codes[c['document_id']]}:{c['chunk_index']}"

    def tags(items):
        return [tag(c) for c in items]

    def retrieve(q,selected):
        t=perf_counter()
        pool=b.retrieve_candidates(q,selected,model)
        pool=b.enrich_candidates(pool,b.context_indexes)
        pool=b.enrich_table_candidates(pool,b.table_indexes)
        ranked=b.rerank_candidates(q,pool,ranker)
        return ranked,perf_counter()-t

    def select(q,ranked,selected,k):
        t=perf_counter()
        chosen=b.expand_table_evidence(ranked_candidates=ranked,selected_documents=selected,
            table_indexes=b.table_indexes,context_indexes=b.context_indexes,final_k=k)
        if k==5:
            chosen=b.apply_temporal_reranking(q,ranked,chosen,selected)
        else:
            # Retain any production promotion at depth five, then backfill to ten.
            first,_=select(q,ranked,selected,5)
            chosen=unique(first+chosen+ranked)[:k]
        return chosen,perf_counter()-t

    def measure(key,chosen,cost,duplicates=0,removed=()):
        t=perf_counter()
        final=b.append_reconstructed_evidence(chosen,b.reconstruction_indexes,
                                              max_extra_chars=b.MAX_EXTRA_CHARS)
        elapsed=cost+perf_counter()-t
        hits={k:[tag(c) for c in chosen if codes[c["document_id"]]==k
                 and c["chunk_index"] in gold[k]] for k in REQUIRED[key]}
        sets=[words(c) for c in chosen]
        near=sum(similarity(s,z)>=THRESHOLD for i,s in enumerate(sets) for z in sets[:i])
        return dict(selected=tags(chosen),sources=len(final),supplements=len(final)-len(chosen),
                    hits=hits,complete=all(hits.values()),coverage=sum(map(bool,hits.values()))/len(hits),
                    duplicate_ids_removed=duplicates,near_duplicate_pairs=near,pruned=tags(removed),
                    characters=sum(len(c["text"].strip()) for c in final),
                    retrieval_seconds=round(elapsed,6))

    details=[]
    drift=[]
    for key in KEYS:
        row=rows[key]
        selected=[docs[k] for k in row["selection"]]
        q=row["question"]
        ranked,cost=retrieve(q,selected)
        base,ts=select(q,ranked,selected,5)
        metrics={"baseline":measure(key,base,cost+ts)}
        final=b.append_reconstructed_evidence(base,b.reconstruction_indexes,
                                              max_extra_chars=b.MAX_EXTRA_CHARS)
        if [(codes[c["document_id"]],int(c["chunk_index"]),list(c["pages"]),
             bool(c.get("table_reconstructed")),bool(c.get("temporal_promoted"))) for c in final] != [
             (s["doc"],s["chunk"],s["pages"],s["reconstructed"],s["promoted"]) for s in row["sources"]]:
            drift.append(key+" original")
        wide,tw=select(q,ranked,selected,10)
        metrics["A"]=measure(key,wide,cost+tw)
        parts,part_details=[],[]
        if key in COMPOUND:
            split_cost=0
            for sub in traces[key]["subquestions"]:
                sq=sub["query"]
                subrank,tc=retrieve(sq,selected)
                chunk_list,tt=select(sq,subrank,selected,5)
                split_cost+=tc+tt
                parts.append(chunk_list)
                part_details.append(dict(query=sq,top5=tags(chunk_list)))
                if tags(chunk_list)!=sub["top5"]:
                    drift.append(key+" "+sq)
            for p in "BCDE":
                start=perf_counter()
                merged,dups,removed=combine(parts,p)
                metrics[p]=measure(key,merged,split_cost+(perf_counter()-start),dups,removed)
        else:
            # Manually identified simple controls share the unchanged production result.
            for p in "BCDE":
                metrics[p]=dict(metrics["baseline"])
        for m in metrics.values():
            m["extra_characters"]=m["characters"]-metrics["baseline"]["characters"]
        details.append(dict(id=key,query=q,parts=part_details,policies=metrics))
        print(key," | ".join(f"{p} {int(m['complete'])}/{m['sources']}src" for p,m in metrics.items()),flush=True)

    summary={}
    for group,keys in [("compound",COMPOUND),("simple_controls",("M01","M02","M04"))]:
        summary[group]={}
        for policy in POLICIES:
            ms=[r["policies"][policy] for r in details if r["id"] in keys]
            summary[group][policy]=dict(complete=sum(m["complete"] for m in ms),total=len(ms),
                mean_coverage=round(mean(m["coverage"] for m in ms),4),
                mean_sources=mean(m["sources"] for m in ms),
                mean_chars=mean(m["characters"] for m in ms),
                mean_extra_chars=mean(m["extra_characters"] for m in ms),
                mean_retrieval_seconds=round(mean(m["retrieval_seconds"] for m in ms),4))
    report=dict(policies=POLICIES,config=config,known_chunks=gold,replay_drift=drift,
                summary=summary,details=details,similarity_threshold=THRESHOLD,
                notes=["Evidence hits use known chunk IDs only. No answer quality grading.",
                       "Manual splits search all selected documents. B-E reuse baseline for simple controls.",
                       "Time sums shared retrieval stages plus policy-specific selection, excluding model load and generation.",
                       "Characters include source text after H, excluding prompt formatting. Fewer characters need not mean fewer tokens."])
    output=args.pilot.parent/datetime.now().strftime("context_budget_%Y%m%d_%H%M%S_%f.json")
    with output.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
    print("Saved",output)
    if drift:
        raise SystemExit(f"Replay drift: {drift}. Review before comparing policies.")
    print("Saved pilot and subquestion rankings reproduced.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",type=Path,default=LOCAL/"multidoc_pilot_5f12c1873b2e.json")
    p.add_argument("--diagnostics",type=Path,default=LOCAL/"multidoc_diagnostics_20270101_233229_658219.json")
    p.add_argument("--doc-id",action="append",default=[],metavar="CODE=UUID")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=p.parse_args()
    rows,traces,gold,config=inputs(args)
    check_saved(traces,gold)
    if args.run:
        run(args,rows,traces,gold,config)
    else:
        print("Offline input and merge checks passed. Add --run for the model replay.")


if __name__=="__main__":
    main()
