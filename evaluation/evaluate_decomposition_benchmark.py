"""Offline DocuMind decomposition benchmark. Only --run loads models.
Requires the existing evaluation scripts and trusted local document caches.
"""
import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter
from evaluation import compare_auto_decomposition as auto
from evaluation import diagnose_auto_decomposition as depth
from evaluation import diagnose_multidoc as diag
from evaluation import compare_multidoc_context_budget as budget

HERE = Path(__file__).resolve().parent
COUNTS = dict(independent=8,shared_time=5,numerical=4,partial=4,simple_and=5,dependent=4)
require = diag.require


def check(data):
    rows, facts = data["questions"], data["facts"]
    require(Counter(r["category"] for r in rows)==COUNTS,"Category counts changed")
    require(len({r["question"].casefold() for r in rows})==30,"Duplicate questions")
    require({r["id"] for r in rows}=={f"D{i:02}" for i in range(1,31)},"Invalid IDs")
    require(set(data["documents"])==set("ECSAO"),"Expected five PDFs")
    for r in rows:
        sel=r["selection"]
        require(len(sel)==len(set(sel))>=2 and set(sel)<=set(data["documents"]),r["id"]+" selection")
        require(r["expected_route"] in ("split","keep") and r["facts"],r["id"]+" labels")
        for name in r["facts"]:
            f=facts[name]
            require(f["doc"] in sel and type(f["chunk"]) is int and f["chunk"]>=0 and
                    f["reference"] and f["check_terms"],r["id"]+" invalid fact "+name)
    depth.check_merge()


def routing(rows):
    out=[]
    counts=Counter()
    for r in rows:
        parts=auto.route(r["question"],len(r["selection"]))
        require(len(parts) in (1,2) and all(p.strip() for p in parts),"Unexpected router output")
        split=len(parts)==2
        expected=r["expected_route"]=="split"
        outcome=("TP" if expected else "FP") if split else ("FN" if expected else "TN")
        counts[outcome]+=1
        out.append(dict(**r,parts=parts,outcome=outcome))
    tp,fp,fn,tn=[counts[k] for k in ("TP","FP","FN","TN")]
    return out,dict(total=len(rows),correct=tp+tn,TP=tp,FP=fp,FN=fn,TN=tn,
        accuracy=round((tp+tn)/len(rows),4),precision=round(tp/max(1,tp+fp),4),
        recall=round(tp/max(1,tp+fn),4),f1=round(2*tp/max(1,2*tp+fp+fn),4),
        missed_splits=[r["id"] for r in out if r["outcome"]=="FN"],
        false_splits=[r["id"] for r in out if r["outcome"]=="FP"])


def clean(s):
    return re.sub(r"[^a-z0-9.]","",s.casefold())


def audit_anchors(docs,facts):
    issues={}
    for name,f in facts.items():
        doc=docs[f["doc"]]
        i=f["chunk"]
        require(i<len(doc["chunks"]),f"Missing chunk for {name}")
        text=clean(doc["chunks"][i]["text"])
        terms=[clean(t) for t in f["check_terms"]]
        if not all(t in text for t in terms):
            candidates=[j for j,c in enumerate(doc["chunks"])
                        if all(t in clean(c["text"]) for t in terms)]
            issues[name]=dict(doc=f["doc"],expected=i,possible_alternatives=candidates[:12])
    return issues


def retrieve(b,model,ranker,docs,row,queries):
    selected=[docs[k] for k in row["selection"]]
    codes={doc["document_id"]:k for k,doc in docs.items()}
    allowed={doc["document_id"] for doc in selected}
    def tags(items):
        return [f"{codes[c['document_id']]}:{c['chunk_index']}" for c in items]
    start=perf_counter()
    groups=[]
    for q in queries:
        pool=b.retrieve_candidates(q,selected,model)
        pool=b.enrich_candidates(pool,b.context_indexes)
        pool=b.enrich_table_candidates(pool,b.table_indexes)
        ranked=b.rerank_candidates(q,pool,ranker)
        top=b.expand_table_evidence(ranked_candidates=ranked,selected_documents=selected,
            table_indexes=b.table_indexes,context_indexes=b.context_indexes,final_k=5)
        top=b.apply_temporal_reranking(q,ranked,top,selected)
        groups.append(budget.unique(top+ranked)[:7] if len(queries)>1 else top)
    merged,removed=depth.merge(groups) if len(groups)>1 else (groups[0],[])
    final=b.append_reconstructed_evidence(merged,b.reconstruction_indexes,
                                          max_extra_chars=b.MAX_EXTRA_CHARS)
    elapsed=perf_counter()-start
    require(all(c["document_id"] in allowed for c in final),"Foreign source "+row["id"])
    require(len(set(tags(merged)))==len(merged),"Duplicate selection "+row["id"])
    return dict(queries=queries,groups=[tags(g) for g in groups],selected=tags(merged),
        pruned=tags(removed),sources=len(final),characters=sum(len(c["text"]) for c in final),
        retrieval_seconds=round(elapsed,5))


def score(result,row,facts):
    anchors=sorted({f"{facts[n]['doc']}:{facts[n]['chunk']}" for n in row["facts"]})
    missing=[tag for tag in anchors if tag not in result["selected"]]
    return dict(**result,anchors=anchors,missing=missing,complete=not missing,
                recall=(len(anchors)-len(missing))/len(anchors))


def summarize(rows):
    if not rows:
        return {"total":0}
    summary={"total":len(rows)}
    for mode in ("baseline","automatic"):
        values=[r[mode] for r in rows]
        summary[mode]=dict(complete=sum(v["complete"] for v in values),
            **{"mean_"+k:round(sum(v[k] for v in values)/len(rows),4)
               for k in ("recall","sources","characters","retrieval_seconds")})
    summary["improved"]=[r["id"] for r in rows if r["automatic"]["recall"]>r["baseline"]["recall"]]
    summary["regressed"]=[r["id"] for r in rows if r["automatic"]["recall"]<r["baseline"]["recall"]]
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=HERE/"decomposition_benchmark.json")
    parser.add_argument("--doc-id",action="append",default=[],metavar="CODE=UUID")
    mode=parser.add_mutually_exclusive_group()
    for flag in ("check","audit","run"):
        mode.add_argument("--"+flag,action="store_true")
    args=parser.parse_args()
    data=json.loads(args.dataset.read_text(encoding="utf-8-sig"))
    check(data)
    rows,metrics=routing(data["questions"])
    print("Routing",json.dumps(metrics))
    for r in rows:
        if r["outcome"] in ("FN","FP"):
            print(r["id"],r["outcome"],r["question"])
    if not (args.audit or args.run):
        print("Dataset and merge checks passed. Use --audit or --run.")
        return

    from backend import main as b
    diag.FILES.update(data["documents"])
    docs=diag.load_docs(b,sorted(data["documents"]),dict(x.split("=",1) for x in args.doc_id))
    issues=audit_anchors(docs,data["facts"])
    print("Anchor warnings",json.dumps(issues))
    if args.audit:
        return
    require(b.CANDIDATE_K==50 and b.FINAL_K==5 and b.ENABLE_TEMPORAL_RERANKING
            and b.ENABLE_CONTEXT_ENRICHMENT and b.ENABLE_TABLE_ENRICHMENT
            and b.ENABLE_TABLE_RECONSTRUCTION,"Unexpected backend settings")
    model=b.load_embedding_model()
    ranker=b.CrossEncoder(b.RERANKER_NAME)
    model.encode(["warmup"],convert_to_numpy=True)
    ranker.predict([["warmup","example"]])
    for r in rows:
        base=retrieve(b,model,ranker,docs,r,[r["question"]])
        reuse=r["parts"]==[r["question"]]
        proposed=base if reuse else retrieve(b,model,ranker,docs,r,r["parts"])
        r["baseline_reused"]=reuse
        r["anchor_warnings"]=sorted(set(r["facts"]) & set(issues))
        for label,result in (("baseline",base),("automatic",proposed)):
            r[label]=score(result,r,data["facts"])
        print(r["id"],r["outcome"],"missing",r["baseline"]["missing"],"->",
              r["automatic"]["missing"],flush=True)

    valid=[r for r in rows if not r["anchor_warnings"]]
    groups={"all_provisional":rows,"without_anchor_warnings":valid,
            "expected_split":[r for r in valid if r["expected_route"]=="split"],
            "actually_split":[r for r in valid if len(r["parts"])==2]}
    groups.update({k:[r for r in valid if r["category"]==k] for k in COUNTS})
    summary={k:summarize(group) for k,group in groups.items()}
    out=HERE/".local_answers"/"multidoc_v1"/"decomposition_benchmark"
    out.mkdir(parents=True,exist_ok=True)
    path=out/datetime.now().strftime("benchmark_k7_%Y%m%d_%H%M%S_%f.json")
    with path.open("x",encoding="utf-8") as stream:
        json.dump(dict(routing=metrics,summary=summary,anchor_warnings=issues,
            facts=data["facts"],details=rows,retrieval=b.health_check()["retrieval"],
            note="Primary chunk ID coverage only. Equivalent evidence can be missed. "
                 "Unsplit rows reuse baseline timing. Missing facts and refusals need manual review. "
                 "No generation or semantic grading."),stream,indent=2,ensure_ascii=False)
    print("Without anchor warnings",json.dumps(summary["without_anchor_warnings"],indent=2))
    print("Saved",path)


if __name__=="__main__":
    main()
