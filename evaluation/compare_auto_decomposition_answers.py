"""Compare saved baseline and manual answers with automatic depth 7 for M03/M05.
Default --check is offline. --replay verifies contexts. Only --run generates.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from evaluation import diagnose_auto_decomposition as depth
from evaluation.compare_multidoc_answers import audit, digest, save

ROOT = depth.ROOT
require = depth.diag.require
read = depth.budget.read
KEYS = ("M03", "M05")


def prepare(args):
    rows, gold = depth.prepare(args.report)
    previous = read(args.answers)
    benchmark = read(args.depth)
    require(benchmark["reference"] == args.report.name and not benchmark["replay_drift"],
            "Depth report has drift or a different reference")
    pairs = {r["id"]:r for r in previous["details"]}
    plan = {}
    for k in KEYS:
        row = rows[k]
        pair = pairs[k]
        base = pair["baseline"]
        manual = pair["strategy_E"]
        require(base["question"] == row["question"] and base["selection"] == row["selection"],
                k+" question or selection mismatch")
        require(base["answer"].strip() and manual["answer"].strip(), k+" missing cached answer")
        require([p["query"] for p in pair["parts"]] == row["results"]["manual"]["queries"],
                k+" manual split mismatch")
        for name, old in (("baseline",base), ("manual",manual)):
            tags = [f"{s['doc']}:{s['chunk']}" for s in old["sources"] if not s.get("reconstructed")]
            require(tags == row["results"][name]["selected"], k+" cached sources changed: "+name)
        ref, = [r for r in benchmark["details"] if r["id"]==k and r["mode"]=="automatic"]
        queries = depth.auto.route(row["question"], len(row["selection"]))
        require(queries == [p["query"] for p in ref["traces"]], k+" automatic split changed")
        expected = ref["depths"]["7"]
        require(expected["complete"] and len(queries)==2, k+" incomplete depth-7 reference")
        plan[k] = dict(row=row, queries=queries, expected=expected, baseline=base, manual=manual)
        print(k, "baseline and manual cached | expected automatic sources",expected["sources"])
    return plan, gold, previous


def replay(b, docs, model, ranker, case):
    row = case["row"]
    selected = [docs[k] for k in row["selection"]]
    codes = {d["document_id"]:k for k,d in docs.items()}
    def tags(chunks):
        return [f"{codes[c['document_id']]}:{c['chunk_index']}" for c in chunks]

    groups = []
    start = time.perf_counter()
    for q in case["queries"]:
        pool = b.retrieve_candidates(q,selected,model)
        pool = b.enrich_candidates(pool,b.context_indexes)
        pool = b.enrich_table_candidates(pool,b.table_indexes)
        ranked = b.rerank_candidates(q,pool,ranker)
        top = b.expand_table_evidence(ranked_candidates=ranked,selected_documents=selected,
            table_indexes=b.table_indexes,context_indexes=b.context_indexes,final_k=5)
        top = b.apply_temporal_reranking(q,ranked,top,selected)
        groups.append(depth.budget.unique(top+ranked)[:7])
    merged, removed = depth.merge(groups)
    final = b.append_reconstructed_evidence(merged,b.reconstruction_indexes,
                                            max_extra_chars=b.MAX_EXTRA_CHARS)
    elapsed = time.perf_counter()-start
    actual = dict(subquery_results=[tags(g) for g in groups], selected=tags(merged),
                  pruned=tags(removed), sources=len(final), characters=sum(len(c["text"]) for c in final))
    for field, value in actual.items():
        require(value == case["expected"][field], f"{row['id']} drift in {field}: {value}")
    sources = []
    for n,c in enumerate(final,1):
        code = codes[c["document_id"]]
        require(code in row["selection"] and c["text"].strip(), "Unexpected or empty source")
        sources.append(dict(number=n,doc=code,filename=docs[code]["filename"],
            chunk=int(c["chunk_index"]),pages=list(c["pages"]),
            reconstructed=bool(c.get("table_reconstructed"))))
    return final, sources, round(elapsed,4)


def generate(plan, generator, args):
    output = []
    new = 0
    for k, case in plan.items():
        path = case["cache"]
        row = case["row"]
        hit = path.is_file()
        if hit:
            entry = read(path)
            require(entry["fingerprint"]==case["token"] and entry["answer"].strip(), "Invalid cache")
        else:
            if new:
                time.sleep(5)
            print(k,"generating automatic answer",flush=True)
            start = time.perf_counter()
            # No grading guide, reference answer or manual subquestions enter the prompt.
            answer = generator.generate_answer(row["question"], case["chunks"])
            seconds = time.perf_counter()-start
            require(isinstance(answer,str) and answer.strip(), k+" empty response")
            entry = dict(answer=answer.strip(),generation_seconds=round(seconds,4),
                         fingerprint=case["token"])
            save(path,entry)
            new += 1
        result = dict(id=k,question=row["question"],parts=case["queries"],
                      review_guide=case["baseline"]["review_guide"],review_status="pending")
        print("\n",k,row["question"])
        for name, data in (("baseline",case["baseline"]),("manual",case["manual"]),
                           ("automatic",dict(**entry,sources=case["sources"],cache_hit=hit,
                                             retrieval_seconds=case["seconds"]))):
            checks = audit(data["answer"], data["sources"], case["baseline"]["required_documents"])
            result[name] = dict(data)
            result[name]["audit"] = checks
            print(name, data["answer"], "\nCitations", checks)
        output.append(result)
    path = ROOT/datetime.now().strftime("auto_answers_k7_%Y%m%d_%H%M%S_%f.json")
    save(path, dict(details=output,baseline_reused=2,manual_reused=2,new_answers=new,
                    automatic_cache_hits=2-new,label=args.label,depth_report=args.depth.name,
                    historical_report=args.answers.name,
                    note="Historical baseline and manual answers. Citation audit checks source "
                         "numbers and document coverage only. Review claim support manually."))
    print("Reused 4 historical answers | automatic cached",2-new,"| new",new)
    print("Saved",path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,default=ROOT/"auto_decomposition_20270101_235911_935257.json")
    p.add_argument("--depth",type=Path,default=ROOT/"decomposition_depth_20270102_115129_388559.json")
    p.add_argument("--answers",type=Path,default=ROOT/"multidoc_answers_E_20270101_234108_940849.json")
    p.add_argument("--doc-id",action="append",default=[],metavar="CODE=UUID")
    p.add_argument("--label",default="v1",help="Change if external model settings change")
    mode=p.add_mutually_exclusive_group()
    for flag in ("check","replay","run"):
        mode.add_argument("--"+flag,action="store_true")
    args=p.parse_args()
    plan,gold,previous=prepare(args)
    if not (args.run or args.replay):
        print("Saved input checks passed. No generation.")
        return
    from backend import main as b
    from src import answer_generator as generator
    require(b.health_check()["retrieval"]==previous["retrieval"],"Retrieval settings changed")
    version=hashlib.sha256(Path(generator.__file__).read_bytes()).hexdigest()
    require(version==previous["generator_sha256"],"Generator file differs from manual experiment. Check version and line endings.")
    docs=depth.diag.load_docs(b,sorted("ECAS"),dict(x.split("=",1) for x in args.doc_id))
    model=b.load_embedding_model()
    ranker=b.CrossEncoder(b.RERANKER_NAME)
    for k,case in plan.items():
        for code in case["row"]["selection"]:
            require(depth.diag.anchors(code,docs[code])==gold[k][code],code+" anchors changed")
        chunks,sources,seconds=replay(b,docs,model,ranker,case)
        token=digest([args.label,version,case["row"]["question"],sources,[c["text"] for c in chunks]])
        path=ROOT/"auto_k7_cache"/f"{k}_{token}.json"
        case.update(chunks=chunks,sources=sources,seconds=seconds,token=token,cache=path)
        print(k,"depth 7 matched |","cached" if path.exists() else "pending")
    if args.run:
        generate(plan,generator,args)


if __name__=="__main__":
    main()
