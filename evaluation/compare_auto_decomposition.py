"""Offline routing experiment. Run with --check first and --run for retrieval."""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from time import perf_counter
from evaluation import compare_multidoc_context_budget as budget
from evaluation import diagnose_multidoc as diag

ROOT = diag.LOCAL
# Benchmark labels are used only after routing. M06 is partially answerable.
EXPECTED = {"M03", "M05", "M06"}
WH = r"(?:what|which|where|when|why|how|who)\b"
METRIC = re.compile(r"\b(?:rates?|change|growth|index|total|count|share|average|cost|price|percentage)\b", re.I)
PERIOD = r"(?:(?:January|February|March|April|May|June|July|August|September|October|November|December)(?: \d{4})?|\d{4})"


def route(question, count):
    """Prefer a single query when a second clause depends on the first."""
    keep = [question]
    if count < 2:
        return keep
    text = " ".join(question.split())
    text = re.sub(r"\s+Cite (?:each|both) reports? separately\.?$", "", text, flags=re.I)
    text = text.rstrip("?. ")
    pieces = re.split(r"\s*,?\s+and\s+", text, flags=re.I)
    if len(pieces) != 2:
        return keep
    left, right = pieces
    if re.search(r"\b(it|its|they|their|this|that|those|these|them|former|latter|same)\b", right, re.I):
        return keep
    if re.match(WH, left, re.I) and re.match(WH, right, re.I):
        if min(len(left.split()), len(right.split())) >= 4:
            return [left+"?", right[0].upper()+right[1:]+"?"]
    # Carry an explicit leading time constraint to both metric queries.
    m = re.fullmatch(rf"(?:for|in) ({PERIOD}),? (?:give|report|provide|state) (.+)", left, re.I)
    if m and METRIC.search(m[2]) and METRIC.search(right):
        if re.search(rf"\b{PERIOD}\b", right, re.I):
            return keep
        return [f"What was {metric} in {m[1]}?" for metric in (m[2],right)]
    return keep


def checks():
    examples = [
        ("What was December unemployment and did it change from November?",1),
        ("Which model performed best and why was it selected?",1),
        ("What are the advantages and disadvantages of caching?",1),
        ("What was the difference between training and testing?",1),
        ("For June 2024, report the vacancy rate and the monthly price change.",2),
        ("Which system recorded the highest throughput, and how many trials were conducted?",2),
        ("For 2024, give the growth rate and the price change in 2023.",1),
    ]
    for q,n in examples:
        diag.require(len(route(q,2))==n and route(q,1)==[q],q)
    diag.require(all("June 2024" in x for x in route(examples[4][0],2)), "Dropped shared date")


def run(args, rows):
    from backend import main as b
    from src.temporal_reranker import apply_temporal_reranking
    from inspect import signature
    diag.require("strict_multidoc" in signature(apply_temporal_reranking).parameters
                 and b.ENABLE_TEMPORAL_RERANKING, "Strict must be installed and enabled")
    diag.FILES["O"]="cpu-sched.pdf"
    docs=diag.load_docs(b, sorted({c for r in rows for c in r["selection"]}),
                        dict(v.split("=",1) for v in args.doc_id))
    codes={d["document_id"]:k for k,d in docs.items()}
    model=b.load_embedding_model()
    ranker=b.CrossEncoder(b.RERANKER_NAME)
    model.encode(["warmup"],convert_to_numpy=True)
    ranker.predict([["warmup","example"]])

    def tags(chunks):
        return [f"{codes[c['document_id']]}:{c['chunk_index']}" for c in chunks]

    def retrieve(q, selected):
        pool=b.retrieve_candidates(q,selected,model)
        pool=b.enrich_candidates(pool,b.context_indexes)
        pool=b.enrich_table_candidates(pool,b.table_indexes)
        ranked=b.rerank_candidates(q,pool,ranker)
        top=b.expand_table_evidence(ranked_candidates=ranked,selected_documents=selected,
            table_indexes=b.table_indexes,context_indexes=b.context_indexes,final_k=5)
        return b.apply_temporal_reranking(q,ranked,top,selected)

    def evaluate(queries, selected):
        start=perf_counter()
        groups=[retrieve(q,selected) for q in queries]
        if len(groups)==1:
            merged,removed=groups[0],[]
        else:
            merged,_,removed=budget.combine(groups,"E")
        context=b.append_reconstructed_evidence(merged,b.reconstruction_indexes,
                                                max_extra_chars=b.MAX_EXTRA_CHARS)
        elapsed=perf_counter()-start
        allowed={d["document_id"] for d in selected}
        diag.require(all(c["document_id"] in allowed for c in context),"Foreign source")
        diag.require(len(set(tags(merged)))==len(merged),"Duplicate context")
        return dict(queries=queries,top5=[tags(g) for g in groups],selected=tags(merged),
                    pruned=tags(removed),sources=len(context),seconds=round(elapsed,4),
                    characters=sum(len(c["text"]) for c in context))

    # Evidence references never influence the query or ranking.
    gold={k:diag.anchors(k,docs[k]) for k in "ECAS"}
    diag.require(all(gold.values()),"Evidence anchors changed")
    required={"M01":{"E":[3]},"M02":{"E":[3]},"M03":{k:gold[k] for k in "EC"},
              "M04":{"O":[7]},"M05":{k:gold[k] for k in "AS"}}
    def score(key,result):
        if key not in required:
            return None
        return {c:any(f"{c}:{i}" in result["selected"] for i in indices)
                for c,indices in required[key].items()}

    details=[]
    for row in rows:
        key,q=row["id"],row["question"]
        selected=[docs[c] for c in row["selection"]]
        parts=route(q,len(selected))
        base=evaluate([q],selected)
        auto=evaluate(parts,selected) if len(parts)>1 else base
        manual=None
        if key in ("M03","M05"):
            manual=evaluate([p for _,p in diag.PARTS[key]],selected)
        results=dict(baseline=base,automatic=auto)
        if manual:
            results["manual"]=manual
        scores={name:score(key,r) for name,r in results.items()}
        details.append(dict(id=key,question=q,selection=row["selection"],parts=parts,
                            results=results,evidence=scores,reused_baseline=len(parts)==1))
        print(key, scores, "automatic", auto["selected"],flush=True)
    summary={}
    for name in ("baseline","manual","automatic"):
        summary[name]=[d["id"] for d in details if d["id"] in ("M03","M05")
                       and all(d["evidence"][name].values())]
    summary["missing_control_evidence"]=[d["id"] for d in details
        if d["id"] in ("M01","M02","M04") and not all(d["evidence"]["automatic"].values())]
    summary["routed"]=[d["id"] for d in details if len(d["parts"])>1]
    path=ROOT/datetime.now().strftime("auto_decomposition_%Y%m%d_%H%M%S_%f.json")
    with path.open("x",encoding="utf-8") as f:
        json.dump(dict(summary=summary,details=details,anchors=required,
            note="Development pilot only. M06 and M07 need manual answer review. No generation. "
                 "Unsplit queries reuse the baseline. Manual comparison uses current Strict."),
                  f,indent=2,ensure_ascii=False)
    print(summary,"\nSaved",path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",type=Path,default=ROOT/"multidoc_pilot_5f12c1873b2e.json")
    parser.add_argument("--doc-id",action="append",default=[],metavar="CODE=UUID")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=parser.parse_args()
    checks()
    rows=budget.read(args.pilot)["details"]
    diag.require(sorted(r["id"] for r in rows)==[f"M{i:02}" for i in range(1,8)],"Pilot mismatch")
    for row in rows:
        parts=route(row["question"],len(row["selection"]))
        print(row["id"]," | ".join(parts))
        diag.require(len(parts)==1+int(row["id"] in EXPECTED),"Unexpected route "+row["id"])
    print("Routing checks passed.")
    if args.run:
        run(args,rows)


if __name__=="__main__":
    main()
