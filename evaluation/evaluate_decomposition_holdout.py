"""Frozen V4 question holdout. Run from the DocuMind project root.
--check verifies files and labels without routing. --audit checks local PDF anchors.
--run writes an exclusive first report. --rerun creates a separate repeat report.
Use trusted project-generated pickle caches only. No generation or HTTP API calls.
"""
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/".local_answers"/"multidoc_v1"/"holdout_v4"
FIRST=OUT/"holdout_v4_first.json"
REVISION="642bce97eafd4b502b9ae6da4b374334eb9f9ae3"
PINNED={
    "backend/main.py": "c9cb1734c95b98673f26ce4122566a9f9356f0722777cad27183f62fb78d9302",
    "evaluation/compare_auto_decomposition.py": "8da6a2d7b590f70c9ffb0e0a24538115a9c39a5094f09cfbf367bbe65bceb70a",
    "evaluation/compare_decomposition_refinements.py": "7a003482613d5afb8795243d4f00738669658ac9603a9f428fb250df2095e101",
    "evaluation/compare_decomposition_rules.py": "19d0a50d1869558404696122001ab3f19c1cbef80eabb13c5d69808b4ae82a78",
    "evaluation/compare_multidoc_context_budget.py": "6bf01844d59dac06b16ec14bcd954c7c155f131e451f3cb6994bec173ef83d09",
    "evaluation/decomposition_holdout.json": "80a33fa84a31490e80503ab02c74d5f951660ab84b0f56917da0d1cd212f55b2",
    "evaluation/diagnose_auto_decomposition.py": "3656f0397e3bcf654b6675de77f9796e06c8b9f14e09f4a75a100624d1bfdded",
    "evaluation/diagnose_multidoc.py": "8b65124434309672095e9938c11071643e600a484e427cc8bc51eb93a0d5dcf3",
    "evaluation/evaluate_decomposition_benchmark.py": "e78ffb393ae70db595e0a1d43eb3484fa453a98b3e8aca82f40f646349577ecd",
    "src/context_enricher.py": "80edfc19933f895bec383788b9210390c4fd65a57a917936026112b36ffba673",
    "src/embeddings.py": "b0052088e783459b5eef6eb3adccf7bcbafda4380a4695340efd418740b594b6",
    "src/hybrid_retriever.py": "f478ca7a8f0522d79c65fea720322e905613189e7a3fec08bb166e93cf58ac8d",
    "src/table_enricher.py": "e789d834124ea457f2939b55c524e0559603757aaa70a12fe5823380f8a68b1c",
    "src/table_reconstruction.py": "1986797b3ffdbfaedcd0b9dec8afa76f3d17c7857ce25d6619b3f78d60ad283b",
    "src/temporal_reranker.py": "be412fd1f64d4b6b852104ced96e5f0709a55715a464f8676c42f24cf4b905ea"
}
COUNTS=dict(independent=10,shared_time=6,acronym=6,dependent=6,partial=6,simple_and=6)


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(path):
    # Windows CRLF and an optional UTF-8 BOM do not change program logic.
    return hashlib.sha256(path.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest()


def preflight():
    changed=[name for name,h in PINNED.items() if not (ROOT/name).is_file() or digest(ROOT/name)!=h]
    require(not changed, "Frozen files missing or changed: "+str(changed)+
            ". Check against "+REVISION+" and the supplied dataset. No files were changed.")
    data=json.loads((HERE/"decomposition_holdout.json").read_text(encoding="utf-8-sig"))
    rows=data["questions"]
    require(Counter(r["category"] for r in rows)==COUNTS,"Category counts differ")
    require({r["id"] for r in rows}=={f"HV{i:02}" for i in range(1,41)},"Invalid IDs")
    require(len({r["question"].casefold() for r in rows})==40,"Duplicate question")
    for r in rows:
        sel=r["selection"]
        require(len(sel)==len(set(sel))>=2 and set(sel)<=set(data["documents"]),r["id"])
        require(r["expected_route"] in ("split","keep") and r["facts"],r["id"])
        require(bool(r["unanswerable_part"])==(r["category"]=="partial"),r["id"])
        for name in r["facts"]:
            f=data["facts"][name]
            require(f["doc"] in sel and f["chunk"]>=0 and f["check_terms"],r["id"]+" "+name)
    print("Frozen V4 verified",REVISION[:12],"| 40 questions |",len(data["facts"]),"reference facts")
    return data


def routing(rows):
    counts=Counter(r["outcome"] for r in rows)
    tp,fp,fn,tn=[counts[k] for k in ("TP","FP","FN","TN")]
    def ratio(n,d):
        return round(n/d,4) if d else None
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,accuracy=ratio(tp+tn,len(rows)),
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),
                missed=[r["id"] for r in rows if r["outcome"]=="FN"],
                false_splits=[r["id"] for r in rows if r["outcome"]=="FP"])


def summarize(rows):
    if not rows:
        return {"total":0}
    out=dict(total=len(rows),routing=routing(rows))
    for mode in ("baseline","V4"):
        scores=[r[mode] for r in rows]
        out[mode]=dict(complete=sum(v["complete"] for v in scores),
            incomplete=[r["id"] for r in rows if not r[mode]["complete"]],
            **{"mean_"+f:round(mean(x[f] for x in scores),4)
               for f in ("recall","sources","characters","retrieval_seconds")})
    delta={r["id"]:r["V4"]["recall"]-r["baseline"]["recall"] for r in rows}
    out["improved"]=[k for k,v in delta.items() if v>0]
    out["regressed"]=[k for k,v in delta.items() if v<0]
    return out


def evaluate(rows, facts, issues, b, docs, model, ranker, ref):
    bench=ref.bench
    details=[]
    for n,row in enumerate(rows,1):
        # Only the question and document count reach the router.
        q=row["question"]
        start=perf_counter()
        parts=ref.rules.route(q,len(row["selection"]),"V3")
        queries=[ref.expand(p) for p in parts] if len(parts)>1 else parts
        routing_seconds=perf_counter()-start
        require(len(queries) in (1,2) and all(x.strip() for x in queries),"Bad route")
        split=len(queries)>1
        require(split or queries==[q],"Unsplit query changed")
        # Keep labels and reference answers out of retrieval.
        request={"id":row["id"],"selection":row["selection"]}
        base=bench.retrieve(b,model,ranker,docs,request,[q])
        v4=bench.retrieve(b,model,ranker,docs,request,queries) if split else base
        expected=row["expected_route"]=="split"
        outcome=("TP" if expected else "FP") if split else ("FN" if expected else "TN")
        details.append(dict(**row,normalized_parts=parts,queries=queries,outcome=outcome,
            routing_seconds=routing_seconds,baseline_reused=not split,
            anchor_warnings=sorted(set(row["facts"])&set(issues)),
            baseline=bench.score(base,row,facts),V4=bench.score(v4,row,facts)))
        print(f"{n}/{len(rows)} retrieved",flush=True)
    return details


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    for flag in ("check","audit","run","rerun"):
        mode.add_argument("--"+flag,action="store_true")
    parser.add_argument("--doc-id",action="append",default=[],metavar="CODE=UUID")
    args=parser.parse_args()
    data=preflight()
    if not (args.audit or args.run or args.rerun):
        print("Input checks passed. No holdout questions routed.")
        return
    if args.run and FIRST.exists():
        raise SystemExit(f"First report preserved at {FIRST}. Use --rerun for a repeat.")
    if args.rerun and not FIRST.exists():
        raise SystemExit("Use --run for the first evaluation.")
    from evaluation import compare_decomposition_refinements as ref
    from backend import main as b
    bench=ref.bench
    require(b.CANDIDATE_K==50 and b.FINAL_K==5 and b.ENABLE_TEMPORAL_RERANKING
            and b.ENABLE_CONTEXT_ENRICHMENT and b.ENABLE_TABLE_ENRICHMENT
            and b.ENABLE_TABLE_RECONSTRUCTION,"Unexpected backend configuration")
    bench.diag.FILES.update(data["documents"])
    choices=dict(x.split("=",1) for x in args.doc_id)
    docs=bench.diag.load_docs(b,sorted(data["documents"]),choices)
    issues=bench.audit_anchors(docs,data["facts"])
    print("Anchor warnings",json.dumps(issues))
    if args.audit:
        print("Audit only. No holdout questions routed.")
        return
    corpus={}
    for code,doc in docs.items():
        records=[(c["text"],c.get("pages",[])) for c in doc["chunks"]]
        corpus[code]=dict(filename=doc["filename"],chunks=len(records),
            sha256=hashlib.sha256(json.dumps(records,ensure_ascii=False).encode()).hexdigest())
    if args.rerun:
        prior=json.loads(FIRST.read_text(encoding="utf-8"))
        require(corpus==prior["corpus"],"Document chunks changed since first evaluation")
    model=b.load_embedding_model()
    ranker=b.CrossEncoder(b.RERANKER_NAME)
    model.encode(["warmup"],convert_to_numpy=True)
    ranker.predict([["warmup","example"]])
    details=evaluate(data["questions"],data["facts"],issues,b,docs,model,ranker,ref)
    clean=[r for r in details if not r["anchor_warnings"]]
    report=dict(revision=REVISION,hashes=PINNED,script_hash=digest(Path(__file__)),
        run_kind="repeat" if args.rerun else "first",utc=datetime.now(timezone.utc).isoformat(),
        corpus=corpus,retrieval=b.health_check()["retrieval"],anchor_warnings=issues,
        summary=summarize(details),without_warnings=summarize(clean),
        by_category={k:summarize([r for r in details if r["category"]==k]) for k in COUNTS},
        split_only=summarize([r for r in details if not r["baseline_reused"]]),
        notes=["New questions on familiar PDFs. Routing measures the split decision only.",
               "Retrieval scores use unique annotated primary chunk IDs. Equivalent evidence may be missed.",
               "The overall summary retains every case. The second summary excludes flagged anchors.",
               "Partial questions score only available evidence. Abstention and answers require separate review.",
               "Unsplit queries reuse baseline results and timing. Routing time is separate."],
        facts=data["facts"],details=details)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/datetime.now().strftime("holdout_v4_repeat_%Y%m%d_%H%M%S_%f.json") if args.rerun else FIRST
    payload=json.dumps(report,indent=2,ensure_ascii=False)
    with path.open("x",encoding="utf-8") as stream:
        stream.write(payload)
    print(json.dumps(report["summary"],indent=2))
    print("Saved",path)


if __name__=="__main__":
    main()
