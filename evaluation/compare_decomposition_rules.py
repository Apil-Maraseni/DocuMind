"""Compare routing and depth-7 retrieval offline. Run from the DocuMind root.

--check validates the historical report and prints proposed query changes.
--run reuses exact V1 query matches unless --fresh is supplied.
No answer generation. Load only trusted project-generated document caches.
"""
import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from evaluation import evaluate_decomposition_benchmark as bench

HERE = Path(__file__).resolve().parent
OUT = HERE / ".local_answers" / "multidoc_v1" / "decomposition_benchmark"
VERSIONS = ("V1", "V2", "V3")
require = bench.require
DATE = re.compile(r"^(in|for|during) (" + bench.auto.PERIOD + r"),\s*(.+)$", re.I)
START = re.compile(r"^(?:(?:at|by|after|in)\s+(?:(?:about|approximately)\s+)?how|"
                   r"what|where|when|which|who|why|how|identify|name|state|list|describe|explain)\b", re.I)
DEPENDENT = re.compile(r"\b(it|its|they|their|them|those|these|that|this|same|former|latter|"
                       r"above|previously|respectively|there|such|either|both)\b", re.I)


def question(text):
    text = text.strip(" ,;?.")
    return text[:1].upper() + text[1:] + "?"


def extended(q, count):
    """V2 preserves V1 splits and handles two additional independent clauses."""
    initial = bench.auto.route(q, count)
    if count < 2 or len(initial) == 2:
        return initial
    text = " ".join(q.split()).rstrip("?. ")
    date = DATE.fullmatch(text)
    body = date[3] if date else text
    pieces = re.split(r"\?\s+|;\s+|,?\s+and\s+", body, flags=re.I)
    if len(pieces) != 2:
        return initial
    left, right = pieces
    if date:
        if re.search(r"\b(?:" + bench.auto.PERIOD + r")\b",right,re.I):
            return initial
        right = re.sub(r"\s+(?:in |during )?(?:that|the same) (?:month|year)$", "", right, flags=re.I)
    if DEPENDENT.search(right) or re.search(r"\b(compared with|compared to|relative to)\s*$",right,re.I):
        return initial
    if not all(START.match(s) and len(s.split())>=3 for s in (left,right)):
        return initial
    prefix = f"{date[1]} {date[2]}, " if date else ""
    return [question(prefix+s) for s in (left,right)]


def normalize(part):
    """V3 changes retrieval wording only. Preserve the input for generation."""
    text = part.rstrip("?. ")
    match = DATE.fullmatch(text)
    prefix = match[1]+" "+match[2]+", " if match else ""
    if match:
        text = match[3]
    rules = [
        (r"^(?:identify|name|state) (?:the )?(.+)$", r"What is the \1"),
        (r"^which optimizer trained (.+)$", r"What optimizer was used to train \1"),
        (r"^which (model|classifier|algorithm) was preferred for (.+)$",
         r"Which \1 was selected as the preferred \1 for \2"),
        (r"^which organization supplied (.+)$", r"What organization provided \1"),
        (r"^at (?:about |approximately )?how many (.+?) did (.+?) stabilize(.*)$",
         r"How many \1 did \2 need to stabilize\3"),
        (r"\bmonthly ([\w-]+(?: [\w-]+){0,3}) change in (.+)$",r"monthly change in \1 in \2"),
        (r"\bprojection used for (.+?) rasters$",r"coordinate reference system used for \1 rasters"),
    ]
    for pattern, replacement in rules:
        text = re.sub(pattern,replacement,text,flags=re.I)
    return question(prefix+text)


def route(q, count, version):
    if version=="V1":
        return bench.auto.route(q,count)
    parts=extended(q,count)
    return [normalize(s) for s in parts] if version=="V3" and len(parts)==2 else parts


def controls():
    for q in [
        "How did December unemployment change from November?",
        "Which classifier was selected and why was it preferred?",
        "Name the model and describe its limitations.",
        "What is the difference between precision and recall?",
        "What is the training cost? What was its value in April?",
        "In April 2023, what was the vacancy rate and what was the rate in May 2023?",
    ]:
        for v in VERSIONS:
            require(route(q,2,v)==[q],v+" negative control failed: "+q)
    for v in VERSIONS[1:]:
        q="In April 2023, what was the vacancy rate and how much did wages rise that month?"
        parts=route(q,2,v)
        require(len(parts)==2 and all("April 2023" in s for s in parts),"Shared date lost")
        require(route(q,1,v)==[q],"Single PDF guard failed")
        require(len(route("Name the optimizer and identify the scheduling policy.",2,v))==2,
                "Imperative split failed")


def metrics(rows,version):
    counts=Counter()
    misses,extra=[],[]
    for r in rows:
        split=len(r["routes"][version])==2
        expected=r["expected_route"]=="split"
        counts["TP" if split and expected else "FP" if split else "FN" if expected else "TN"]+=1
        if split!=expected:
            (misses if expected else extra).append(r["id"])
    tp,fp,fn,tn=[counts[k] for k in ("TP","FP","FN","TN")]
    return dict(correct=tp+tn,total=len(rows),TP=tp,FP=fp,FN=fn,TN=tn,
                accuracy=round((tp+tn)/len(rows),4),precision=round(tp/max(1,tp+fp),4),
                recall=round(tp/max(1,tp+fn),4),f1=round(2*tp/max(1,2*tp+fp+fn),4),
                missed=misses,false_splits=extra)


def rescore(result,row,facts):
    raw={k:v for k,v in result.items() if k not in ("anchors","missing","complete","recall")}
    return bench.score(raw,row,facts)


def prepare(args):
    controls()
    data=bench.budget.read(args.dataset)
    bench.check(data)
    old=bench.budget.read(args.reference)
    prior={r["id"]:r for r in old["details"]}
    require(len(prior)==len(old["details"])==30 and data["facts"]==old["facts"],
            "Expected matching 30-case benchmark and fact definitions")
    rows=[]
    for row in data["questions"]:
        key=row["id"]
        saved=prior[key]
        require(all(saved[k]==row[k] for k in row),key+" dataset drift")
        routes={v:route(row["question"],len(row["selection"]),v) for v in VERSIONS}
        require(routes["V1"]==saved["parts"]==saved["automatic"]["queries"],key+" V1 drift")
        require(saved["baseline"]["queries"]==[row["question"]],key+" baseline drift")
        for name in ("automatic","baseline"):
            result=saved[name]
            rescored=rescore(result,row,data["facts"])
            require(all(rescored[k]==result[k] for k in ("anchors","missing","recall","complete")),
                    key+" inconsistent saved score")
        rows.append(dict(**row,routes=routes))
    routing={v:metrics(rows,v) for v in VERSIONS}
    for v,stats in routing.items():
        print(v,stats)
    for r in rows:
        for a,b in (("V1","V2"),("V2","V3")):
            if r["routes"][a]!=r["routes"][b]:
                print(r["id"],b," | ".join(r["routes"][b]))
    return data,old,prior,rows,routing


def summarize(rows):
    summary={}
    for v in ("baseline",*VERSIONS):
        values=[r["results"][v] for r in rows]
        if not values:
            return {}
        summary[v]=dict(total=len(rows),complete=sum(s["complete"] for s in values),
            mean_recall=round(sum(s["recall"] for s in values)/len(rows),4),
            mean_sources=round(sum(s["sources"] for s in values)/len(rows),2),
            mean_characters=round(sum(s["characters"] for s in values)/len(rows),1),
            incomplete=[r["id"] for r in rows if not r["results"][v]["complete"]])
    for a,b in (("V1","V2"),("V1","V3"),("V2","V3")):
        diff={r["id"]:r["results"][b]["recall"]-r["results"][a]["recall"] for r in rows}
        summary[b+"_vs_"+a]=dict(improved=[k for k,x in diff.items() if x>0],
                                  regressed=[k for k,x in diff.items() if x<0])
    return summary


def run(args,data,old,prior,rows,routing):
    from backend import main as b
    require(b.health_check()["retrieval"]==old["retrieval"],"Backend retrieval settings changed")
    bench.diag.FILES.update(data["documents"])
    docs=bench.diag.load_docs(b,sorted(data["documents"]),dict(x.split("=",1) for x in args.doc_id))
    issues=bench.audit_anchors(docs,data["facts"])
    require(issues==old["anchor_warnings"],"Anchor drift. Recheck the original benchmark.")
    model=b.load_embedding_model()
    ranker=b.CrossEncoder(b.RERANKER_NAME)
    cache={}
    counts=Counter()
    drift=[]
    for r in rows:
        key=r["id"]
        r["results"]={}
        r["origin"]={}
        r["anchor_warnings"]=sorted(set(issues)&set(r["facts"]))
        for v in ("baseline",*VERSIONS):
            parts=[r["question"]] if v=="baseline" else r["routes"][v]
            token=(tuple(r["selection"]),tuple(parts))
            ref=prior[key]["baseline" if v=="baseline" else "automatic"]
            if token in cache:
                result=cache[token]
                origin="shared"
            elif v in ("baseline","V1") and not args.fresh:
                result=ref
                origin="historical"
            else:
                result=bench.retrieve(b,model,ranker,docs,r,parts)
                origin="live"
            cache[token]=result
            if v in ("baseline","V1") and result["selected"]!=ref["selected"]:
                drift.append(dict(id=key,version=v,old=ref["selected"],new=result["selected"]))
            counts[origin]+=1
            r["origin"][v]=origin
            r["results"][v]=rescore(result,r,data["facts"])
        print(key,"missing",*(f"{v}={r['results'][v]['missing']}" for v in VERSIONS),flush=True)
    valid=[r for r in rows if not r["anchor_warnings"]]
    summary=summarize(valid)
    categories={c:summarize([r for r in valid if r["category"]==c]) for c in bench.COUNTS}
    report=dict(routing=routing,summary=summary,by_category=categories,details=rows,
        reference=args.reference.name,fresh=args.fresh,origin_counts=dict(counts),
        anchor_warnings=issues,replay_drift=drift,retrieval=old["retrieval"],
        note="Development set. Recall uses specified primary chunks only. "
             "Historical and shared timing is not a new latency benchmark. "
             "No generated answers. Review query meaning separately.")
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/datetime.now().strftime("rules_comparison_%Y%m%d_%H%M%S_%f.json")
    with path.open("x",encoding="utf-8") as handle:
        json.dump(report,handle,indent=2,ensure_ascii=False)
    print(json.dumps(summary,indent=2),"\nSaved",path)
    if drift:
        raise SystemExit("Historical rankings changed. Inspect replay_drift before comparing.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=HERE/"decomposition_benchmark.json")
    parser.add_argument("--reference",type=Path,default=OUT/"benchmark_k7_20270102_120605_518906.json")
    parser.add_argument("--doc-id",action="append",default=[],metavar="CODE=UUID")
    parser.add_argument("--fresh",action="store_true",help="Replay baseline and V1 too")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=parser.parse_args()
    if args.fresh and not args.run:
        parser.error("--fresh requires --run")
    prepared=prepare(args)
    if args.run:
        run(args,*prepared)
    else:
        print("Offline checks passed. Use --run to compare evidence retrieval.")


if __name__=="__main__":
    main()
