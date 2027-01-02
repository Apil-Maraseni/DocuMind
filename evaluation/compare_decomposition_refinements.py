"""DocuMind development comparison. No Gemini calls.

--check validates cached V3 and simulates V5 using saved source IDs.
--run replays retrieval with shared subqueries and measures context sizes.
Run from the project root using trusted local document caches.
"""
import argparse
from datetime import datetime
import json
import re
from statistics import mean
from time import perf_counter
from evaluation import compare_decomposition_rules as rules

bench = rules.bench
require = rules.require
VERSIONS = ("V3", "V4", "V5")
# Retrieval-only glossary. Do not expand acronyms that give away a definition.
GLOSSARY = {
    "CRS": "coordinate reference system",
    "FIFO": "first in first out",
    "SJF": "shortest job first",
    "STCF": "shortest time-to-completion first",
    "GPU": "graphics processing unit",
    "CPU": "central processing unit",
    "CPI-U": "consumer price index for all urban consumers",
    "DEM": "digital elevation model",
    "GIS": "geographic information system",
    "RF": "random forest",
    "TWI": "topographic wetness index",
}
ACRONYM = re.compile(r"(?<![\w-])("+"|".join(map(re.escape,GLOSSARY))+r")(?![\w-])")


def expand(text):
    """Keep the short form and add its meaning once per subquery."""
    if re.search(r"\b(stand for|abbreviation|expand the acronym|full form)\b",text,re.I):
        return text
    seen=set()
    def replace(match):
        token=match.group()
        phrase=GLOSSARY[token]
        if token in seen or phrase.casefold() in text.casefold():
            return token
        seen.add(token)
        return f"{phrase} ({token})"
    return ACRONYM.sub(replace,text)


def preserve(primary, original):
    """Append at most two previously unseen original-query hits, in rank order."""
    return list(dict.fromkeys(primary+original))[:len(primary)+2]


def prepare(args):
    data=bench.budget.read(args.dataset)
    bench.check(data)
    old=bench.budget.read(args.reference)
    require(not old["replay_drift"] and old.get("facts",data["facts"])==data["facts"],"Reference or fact drift")
    prior={r["id"]:r for r in old["details"]}
    require(len(prior)==len(old["details"])==30,"Expected 30 unique cases")
    require(expand(expand("Which CRS?"))==expand("Which CRS?"),"Expansion repeated")
    require(preserve(["A:1"],["A:1","S:1","O:3","C:8"])==["A:1","S:1","O:3"],"Merge failed")
    plans=[]
    for row in data["questions"]:
        key=row["id"]
        saved=prior[key]
        require(all(row[k]==saved[k] for k in row),key+" dataset drift")
        q=row["question"]
        parts=rules.route(q,len(row["selection"]),"V3")
        require(parts==saved["routes"]["V3"],key+" router changed")
        v4=[expand(p) for p in parts] if len(parts)>1 else parts
        for name,queries in (("baseline",[q]),("V3",parts)):
            ref=saved["results"][name]
            require(ref["queries"]==queries,key+" saved queries differ")
            score=rules.rescore(ref,row,data["facts"])
            require(score["anchors"]==ref["anchors"] and score["missing"]==ref["missing"] and score["recall"]==ref["recall"],
                    key+" score drift")
        top=saved["results"]["V3"]["selected"]
        original=saved["results"]["baseline"]["selected"]
        combined=preserve(top,original) if len(parts)>1 else top
        projected=bench.score({"selected":combined},row,data["facts"])
        plans.append(dict(row=row,parts=parts,v4=v4,projected=projected,prior=saved["results"]))
    print("V3 known evidence complete:",sum(p["prior"]["V3"]["complete"] for p in plans),"/ 30")
    print("V4 changed queries:",[p["row"]["id"] for p in plans if p["v4"]!=p["parts"]])
    print("V5 cached ID projection:",sum(p["projected"]["complete"] for p in plans),"/ 30")
    print("V5 projected rescues:",[p["row"]["id"] for p in plans
          if p["projected"]["recall"]>p["prior"]["V3"]["recall"]])
    return data,old,plans


def evaluate(b,docs,model,ranker,plan,facts):
    row=plan["row"]
    selected=[docs[k] for k in row["selection"]]
    codes={d["document_id"]:k for k,d in docs.items()}
    cache={}
    def tags(chunks):
        return [f"{codes[c['document_id']]}:{c['chunk_index']}" for c in chunks]
    def search(q):
        if q not in cache:
            start=perf_counter()
            pool=b.retrieve_candidates(q,selected,model)
            pool=b.enrich_candidates(pool,b.context_indexes)
            pool=b.enrich_table_candidates(pool,b.table_indexes)
            ranked=b.rerank_candidates(q,pool,ranker)
            top=b.expand_table_evidence(ranked_candidates=ranked,selected_documents=selected,
                table_indexes=b.table_indexes,context_indexes=b.context_indexes,final_k=5)
            top=b.apply_temporal_reranking(q,ranked,top,selected)
            cache[q]=(top,bench.budget.unique(top+ranked)[:7],perf_counter()-start)
        return cache[q]

    q=row["question"]
    results={}
    for policy in ("baseline",*VERSIONS):
        parts=[q] if policy=="baseline" else plan["v4"] if policy=="V4" else plan["parts"]
        split=len(parts)>1
        groups=[search(p)[int(split)] for p in parts]
        extra=policy=="V5" and split
        original=search(q)[0] if extra else []
        searches=list(dict.fromkeys(parts+([q] if extra else [])))
        start=perf_counter()
        merged,dropped=bench.depth.merge(groups) if split else (list(groups[0]),[])
        n=len(merged)
        if extra:
            merged=bench.budget.unique(merged+original)[:n+2]
        final=b.append_reconstructed_evidence(merged,b.reconstruction_indexes,
                                              max_extra_chars=b.MAX_EXTRA_CHARS)
        elapsed=perf_counter()-start+sum(cache[p][2] for p in searches)
        require(all(codes[c["document_id"]] in row["selection"] for c in final),"Foreign source")
        require(len(set(tags(merged)))==len(merged),"Repeated chunk")
        raw=dict(queries=searches,groups=[tags(g) for g in groups],selected=tags(merged),
                 added=tags(merged[n:]),pruned=tags(dropped),sources=len(final),
                 characters=sum(len(c["text"]) for c in final),
                 estimated_retrieval_seconds=round(elapsed,5))
        results[policy]=bench.score(raw,row,facts)
    drift=[]
    for policy in ("baseline","V3"):
        for field in ("selected","groups","pruned","sources","characters"):
            if results[policy][field]!=plan["prior"][policy][field]:
                drift.append(policy+"."+field)
    if results["V5"]["selected"]!=plan["projected"]["selected"]:
        drift.append("V5.projection")
    return dict(id=row["id"],category=row["category"],question=q,selection=row["selection"],
                results=results,drift=drift,unique_searches=len(cache))


def summarize(rows):
    if not rows:
        return {}
    out={}
    for name in VERSIONS:
        values=[r["results"][name] for r in rows]
        out[name]=dict(total=len(rows),complete=sum(v["complete"] for v in values),
            incomplete=[r["id"] for r in rows if not r["results"][name]["complete"]],
            **{"mean_"+f:round(mean(v[f] for v in values),4) for f in
               ("recall","sources","characters","estimated_retrieval_seconds")})
    for a,b in (("V3","V4"),("V3","V5"),("V4","V5")):
        diff={r["id"]:r["results"][b]["recall"]-r["results"][a]["recall"] for r in rows}
        out[b+"_vs_"+a]=dict(improved=[k for k,v in diff.items() if v>0],
                              regressed=[k for k,v in diff.items() if v<0])
    return out


def run(args,data,old,plans):
    from backend import main as b
    require(b.health_check()["retrieval"]==old["retrieval"],"Backend settings changed")
    bench.diag.FILES.update(data["documents"])
    docs=bench.diag.load_docs(b,sorted(data["documents"]),dict(x.split("=",1) for x in args.doc_id))
    issues=bench.audit_anchors(docs,data["facts"])
    require(issues==old["anchor_warnings"],"Anchor checks differ. Review the source documents.")
    model=b.load_embedding_model()
    ranker=b.CrossEncoder(b.RERANKER_NAME)
    model.encode(["warmup"],convert_to_numpy=True)
    ranker.predict([["warmup","example"]])
    rows=[]
    for plan in plans:
        r=evaluate(b,docs,model,ranker,plan,data["facts"])
        r["warnings"]=sorted(set(issues)&set(plan["row"]["facts"]))
        rows.append(r)
        print(r["id"],"missing",*(f"{v}={r['results'][v]['missing']}" for v in VERSIONS),
              "added",r["results"]["V5"]["added"],"drift",r["drift"],flush=True)
    valid=[r for r in rows if not r["warnings"]]
    drift={r["id"]:r["drift"] for r in rows if r["drift"]}
    report=dict(reference=args.reference.name,summary=summarize(valid),
        split_only=summarize([r for r in valid if len(r["results"]["V3"]["groups"])>1]),
        replay_drift=drift,anchor_warnings=issues,details=rows,glossary=GLOSSARY,
        note="V5 appends up to two original hits. Timing estimates sum shared searches. "
             "Only primary reference chunks are scored. No answer quality or generation tests.")
    rules.OUT.mkdir(parents=True,exist_ok=True)
    path=rules.OUT/datetime.now().strftime("refinements_%Y%m%d_%H%M%S_%f.json")
    with path.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
    print("Saved",path)
    if drift:
        raise SystemExit("Inspect replay_drift before interpreting results.")
    print(json.dumps(report["summary"],indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=rules.Path,default=rules.HERE/"decomposition_benchmark.json")
    p.add_argument("--reference",type=rules.Path,default=rules.OUT/"rules_comparison_20270102_121039_470742.json")
    p.add_argument("--doc-id",action="append",default=[],metavar="CODE=UUID")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=p.parse_args()
    prepared=prepare(args)
    if args.run:
        run(args,*prepared)
    else:
        print("Offline checks passed. Use --run for live retrieval.")


if __name__=="__main__":
    main()
