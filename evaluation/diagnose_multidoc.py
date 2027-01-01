"""DocuMind M02/M03/M05 retrieval diagnostics. No /ask or answer generation.
Use only trusted DocuMind pickle caches. Run from the project root.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import pickle
import re

LOCAL = Path(__file__).resolve().parent / ".local_answers" / "multidoc_v1" / "trial_1"
FILES = {"E":"empsit_01052024.pdf", "C":"cpi_01112024.pdf",
         "A":"1706.03762v7.pdf", "S":"Sample.pdf"}
# Handwritten subquestions are diagnostics, not an automatic routing algorithm.
PARTS = {
    "M02":[("E","What was December unemployment and did it change from November?")],
    "M03":[("E","What was the overall unemployment rate in December 2023?"),
           ("C","What was the seasonally adjusted monthly change in CPI-U in December 2023?")],
    "M05":[("A","Which GPUs were used to train the Transformer models?"),
           ("S","How many trees gave the best reported Random Forest performance in the landslide study?")],
}
# Used only to evaluate rankings. Never sent to either model.
PATTERNS = {
    "E":r"unemployment rate (?:was unchanged|held) at 3\.7\s*(?:percent|%)",
    "C":r"(?:consumer price index for all urban consumers|cpi\s*[-‐‑–]?\s*u).{0,100}?increased\s+0\.3\s*(?:percent|%)\s+in december.{0,55}?seasonally adjusted",
    "A":r"(?:8|eight)\s+nvidia\s+p100\s+gpus?",
    "S":r"(?:optimal|best) performance.{0,30}?400 trees",
}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def anchors(code, doc):
    hits = []
    for i,c in enumerate(doc["chunks"]):
        clean = " ".join(c["text"].replace("\u00ad","").split())
        if re.search(PATTERNS[code],clean,re.I):
            hits.append(i)
    return hits


def load_docs(b, codes, choices):
    found = {k:[] for k in codes}
    names = {FILES[k].casefold():k for k in codes}
    for path in b.DOCUMENTS_DIR.glob("*.pkl"):
        with path.open("rb") as stream:
            doc = pickle.load(stream)
        if not isinstance(doc,dict):
            continue
        code = names.get(str(doc.get("filename","")).casefold())
        if code and (code not in choices or choices[code]==doc.get("document_id")):
            found[code].append(doc)
    docs = {}
    for code, matches in found.items():
        if len(matches)!=1:
            raise SystemExit(f"{FILES[code]}: expected one upload. IDs: "
                             f"{[d.get('document_id') for d in matches]}. "
                             f"Use --doc-id {code}=UUID for duplicates.")
        doc = matches[0]
        require(doc["chunks"] and len(doc["chunks"])==len(doc["embeddings"]),
                "Invalid cache for "+FILES[code])
        b.register_document(doc)
        docs[code]=doc
    require(len({d["document_id"] for d in docs.values()})==len(docs),"Duplicate IDs")
    return docs


def identity(c):
    return c["document_id"],int(c["chunk_index"])


def interleave(lists, k=5):
    """Alternate lists in input order. Deduplicate by document and chunk."""
    out, seen = [],set()
    for i in range(max(map(len,lists),default=0)):
        for items in lists:
            if i<len(items) and identity(items[i]) not in seen:
                out.append(items[i])
                seen.add(identity(items[i]))
                if len(out)==k:
                    return out
    return out


def diagnose(b, docs, tests, model, ranker, gold):
    codes={doc["document_id"]:k for k,doc in docs.items()}
    def code(c):
        return codes[c["document_id"]]
    def tag(c):
        return f"{code(c)}:{c['chunk_index']}"
    def tags(items):
        return [tag(c) for c in items]
    def positions(items):
        return {identity(c):i for i,c in enumerate(items,1)}
    def evidence(items, parts):
        return {k:(None if not gold[k] else any(code(c)==k and c["chunk_index"] in gold[k]
                                                  and not c.get("table_reconstructed") for c in items))
                for k in parts}
    def choose(q, ranked, selected, temporal=True):
        final=b.expand_table_evidence(ranked_candidates=ranked,selected_documents=selected,
                 table_indexes=b.table_indexes,context_indexes=b.context_indexes,final_k=b.FINAL_K)
        if temporal:
            final=b.apply_temporal_reranking(q,ranked,final,selected)
        return final
    def supplement(items):
        return b.append_reconstructed_evidence(items,b.reconstruction_indexes,
                                               max_extra_chars=b.MAX_EXTRA_CHARS)
    def trial(q, selected, parts):
        pool=b.retrieve_candidates(q,selected,model)
        pool=b.enrich_candidates(pool,b.context_indexes)
        pool=b.enrich_table_candidates(pool,b.table_indexes)
        ranked=b.rerank_candidates(q,pool,ranker)
        chosen=choose(q,ranked,selected)
        final=supplement(chosen)
        global_pos=positions(ranked)
        final_pos=positions(chosen)
        local, per_doc = {},[]
        for doc in selected:
            uid=doc["document_id"]
            k=codes[uid]
            candidates=[c for c in pool if c["document_id"]==uid]
            ordered=[c for c in ranked if c["document_id"]==uid]
            raw=choose(q,ordered,[doc],False)
            adjusted=b.apply_temporal_reranking(q,ordered,raw,[doc])
            per_doc.append(adjusted)
            hybrid,local_pos=positions(candidates),positions(ordered)
            trace=[]
            for i in gold[k]:
                pair=(uid,i)
                rank=global_pos.get(pair)
                trace.append(dict(chunk=i,hybrid=hybrid.get(pair),local_rerank=local_pos.get(pair),
                    global_rerank=rank,final_rank=final_pos.get(pair),
                    score=float(ranked[rank-1]["rerank_score"]) if rank else None))
            local[k]=dict(pool_size=len(candidates),known_evidence=trace,
                          local_G=tags(raw),local_GB=tags(adjusted))
        # Equal document slots are a probe only. Production does not use this policy.
        balanced=interleave(per_doc)
        info=dict(query=q,per_document=local,global_top15=tags(ranked[:15]),
                  top5=tags(chosen),final=tags(final),distribution=dict(Counter(map(code,chosen))),
                  evidence=evidence(chosen,parts),balanced_local_B=tags(balanced),
                  balanced_evidence=evidence(balanced,parts))
        return info,chosen,final,per_doc

    results=[]
    for key,row in tests.items():
        parts=dict(PARTS[key])
        selection=row["selection"]
        selected=[docs[k] for k in selection]
        original,chosen,final,local=trial(row["question"],selected,parts)
        expected=[(s["doc"],s["chunk"],s["pages"],s["reconstructed"],s["promoted"])
                  for s in row["sources"]]
        actual=[(code(c),c["chunk_index"],list(c["pages"]),bool(c.get("table_reconstructed")),
                 bool(c.get("temporal_promoted"))) for c in final]
        result=dict(id=key,pilot_match=actual==expected,saved_sources=expected,
                    pilot_answer=row["answer"],original=original,
                    replayed_sources=[dict(source=i,chunk=tag(c),pages=c["pages"],text=c["text"])
                                      for i,c in enumerate(final,1)])
        if key=="M02":
            # Single-document scope enables B. Use it only as a counterfactual.
            emp=local[selection.index("E")]
            result["employment_only"]=dict(top5=tags(emp),evidence=evidence(emp,parts))
        else:
            subruns,combined,routed=[],[],[]
            for target,question in PARTS[key]:
                info,items,_,bydoc=trial(question,selected,parts)
                info["intended_document"]=target
                subruns.append(info)
                combined.append(items)
                routed.append(bydoc[selection.index(target)])
            result["subquestions"]=subruns
            for label,lists in (("split_both_documents",combined),("split_manual_routing",routed)):
                merged=interleave(lists)
                result[label]=dict(top5=tags(merged),evidence=evidence(merged,parts),
                                   with_H=tags(supplement(merged)))
        print(key,"pilot match",result["pilot_match"],"top5",original["top5"],
              "evidence",original["evidence"],flush=True)
        for name in ("employment_only","split_both_documents","split_manual_routing"):
            if name in result:
                print(" ",name,result[name]["evidence"])
        results.append(result)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",type=Path,default=LOCAL/"multidoc_pilot_5f12c1873b2e.json")
    parser.add_argument("--only",nargs="+",choices=list(PARTS),default=list(PARTS))
    parser.add_argument("--doc-id",action="append",default=[],metavar="CODE=UUID")
    parser.add_argument("--check",action="store_true",help="Validate the saved report only")
    parser.add_argument("--inspect",action="store_true",help="Scan local evidence without ranking")
    args=parser.parse_args()
    saved=json.loads(args.pilot.read_text(encoding="utf-8-sig"))
    rows={r["id"]:r for r in saved["details"]}
    tests={k:rows[k] for k in args.only}
    for key,r in tests.items():
        require(r["selection"]==[k for k in ("EC" if key!="M05" else "AS")],
                key+" unexpected pilot selection")
        require(all(s["doc"] in r["selection"] and s["filename"].casefold()==FILES[s["doc"]].casefold()
                    for s in r["sources"]),key+" unexpected source")
    print("Validated",list(tests))
    if args.check:
        return
    from backend import main as b
    config=b.health_check()["retrieval"]
    require(config==saved["settings"]["retrieval"],"Backend settings differ from the saved pilot")
    codes=sorted({k for row in tests.values() for k in row["selection"]})
    docs=load_docs(b,codes,dict(x.split("=",1) for x in args.doc_id))
    gold={k:anchors(k,d) for k,d in docs.items()}
    for k,hits in gold.items():
        print(k,FILES[k],hits or "UNRESOLVED: review extracted text")
    if args.inspect:
        return
    results=diagnose(b,docs,tests,b.load_embedding_model(),b.CrossEncoder(b.RERANKER_NAME),gold)
    report=dict(pilot=args.pilot.name,config=config,known_chunks=gold,
                reference_excerpts={k:[dict(chunk=i,pages=docs[k]["chunks"][i]["pages"],
                    text=docs[k]["chunks"][i]["text"]) for i in hits] for k,hits in gold.items()},
                note="Known matches are non-exhaustive. Null means unresolved. Manual routing uses "
                     "the expected document. No generation. Replayed text may differ from historical text.",
                results=results)
    path=args.pilot.parent/datetime.now().strftime("multidoc_diagnostics_%Y%m%d_%H%M%S_%f.json")
    with path.open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    print("Saved",path)
    if any(not r["pilot_match"] for r in results):
        print("WARNING: replay differs from saved sources. Investigate before attributing failure.")


if __name__=="__main__":
    main()
