"""Offline M03/M05 depth diagnostics. No generation or backend changes."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from evaluation import compare_auto_decomposition as auto
from evaluation import compare_multidoc_context_budget as budget
from evaluation import diagnose_multidoc as diag

DEPTHS = (5, 7, 10, 15)
ROOT = diag.LOCAL
TARGETS = {"M03": "EC", "M05": "AS"}


def rank(items, item):
    return items.index(item)+1 if item in items else None


def merge(groups):
    """Generalize Strategy E beyond its hardcoded depth of five."""
    raw = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]
    protected = {diag.identity(c) for g in groups for c in g[:2]}
    kept, removed, sets = [], [], []
    for c in budget.unique(raw):
        words = budget.words(c)
        if diag.identity(c) not in protected and any(
                budget.similarity(words, s) >= budget.THRESHOLD for s in sets):
            removed.append(c)
        else:
            kept.append(c)
            sets.append(words)
    return kept, removed


def check_merge():
    groups = [[dict(document_id=k, chunk_index=i, text=f"{k}_{i}") for i in range(15)]
              for k in "xy"]
    groups[1][3]["text"] = groups[0][2]["text"]
    for depth in DEPTHS:
        subset = [g[:depth] for g in groups]
        kept, removed = merge(subset)
        diag.require(len(kept)==2*depth-1 and removed==[groups[1][3]],"Merge check failed")
        if depth==5:
            exact, _, pruned = budget.combine(subset,"E")
            diag.require((kept,removed)==(exact,pruned),"Strategy E mismatch")


def prepare(path):
    check_merge()
    data = budget.read(path)
    rows = {r["id"]:r for r in data["details"]}
    for key, codes in TARGETS.items():
        row = rows[key]
        diag.require(row["selection"]==list(codes), key+" selection changed")
        diag.require(auto.route(row["question"],2)==row["results"]["automatic"]["queries"],
                     key+" automatic split changed")
        diag.require([q for _,q in diag.PARTS[key]]==row["results"]["manual"]["queries"],
                     key+" manual split changed")
        for mode in ("manual","automatic"):
            ref = row["results"][mode]
            diag.require(list(map(len,ref["top5"]))==[5,5], key+" missing top five")
        print(key, "saved splits verified")
    return rows, data["anchors"]


def run(args, rows, gold):
    from backend import main as b
    diag.require(b.CANDIDATE_K==50 and b.FINAL_K==5 and b.ENABLE_TEMPORAL_RERANKING
                 and b.ENABLE_CONTEXT_ENRICHMENT and b.ENABLE_TABLE_ENRICHMENT
                 and b.ENABLE_TABLE_RECONSTRUCTION, "Unexpected backend settings")
    docs=diag.load_docs(b, sorted("ECAS"), dict(s.split("=",1) for s in args.doc_id))
    codes={d["document_id"]:k for k,d in docs.items()}
    for key, required in TARGETS.items():
        for code in required:
            diag.require(diag.anchors(code,docs[code])==gold[key][code],code+" anchor drift")
    model=b.load_embedding_model()
    ranker=b.CrossEncoder(b.RERANKER_NAME)
    cache={}

    def tags(items):
        return [f"{codes[c['document_id']]}:{c['chunk_index']}" for c in items]

    def retrieve(q, selection):
        cache_key=(q,tuple(selection))
        if cache_key in cache:
            return cache[cache_key]
        selected=[docs[k] for k in selection]
        pool=b.retrieve_candidates(q,selected,model)
        # Hybrid retrieval is independent per PDF. Never use concatenation order as global rank.
        hybrid={k:tags([c for c in pool if codes[c["document_id"]]==k]) for k in selection}
        pool=b.enrich_candidates(pool,b.context_indexes)
        pool=b.enrich_table_candidates(pool,b.table_indexes)
        ranked=b.rerank_candidates(q,pool,ranker)
        top=b.expand_table_evidence(ranked_candidates=ranked,selected_documents=selected,
            table_indexes=b.table_indexes,context_indexes=b.context_indexes,final_k=5)
        top=b.apply_temporal_reranking(q,ranked,top,selected)
        # Preserve production slots 1-5 and append unique reranked candidates.
        extended=budget.unique(top+ranked)
        cache[cache_key]=(hybrid,tags(ranked),extended)
        return cache[cache_key]

    details=[]
    drift=[]
    for key, required in TARGETS.items():
        row=rows[key]
        anchors={c:[f"{c}:{i}" for i in gold[key][c]] for c in required}
        for mode in ("automatic","manual"):
            ref=row["results"][mode]
            parts=[]
            traces=[]
            for q in ref["queries"]:
                hybrid, ranked, extended=retrieve(q,row["selection"])
                parts.append(extended)
                positions={tag:dict(hybrid_local=rank(hybrid[c],tag),
                                    rerank_global=rank(ranked,tag),
                                    extended=rank(tags(extended),tag))
                           for c in required for tag in anchors[c]}
                traces.append(dict(query=q,positions=positions,top15=tags(extended[:15])))
            print(key,mode)
            for code,trace in zip(required,traces):
                for tag in anchors[code]:
                    print(" ",tag,trace["positions"][tag])
            depths={}
            for depth in DEPTHS:
                groups=[part[:depth] for part in parts]
                merged,removed=merge(groups)
                final=b.append_reconstructed_evidence(merged,b.reconstruction_indexes,
                                                        max_extra_chars=b.MAX_EXTRA_CHARS)
                selected=tags(merged)
                hits={c:[t for t in anchors[c] if t in selected] for c in required}
                chars=sum(len(c["text"]) for c in final)
                depths[str(depth)]=dict(selected=selected,pruned=tags(removed),hits=hits,
                    complete=all(hits.values()),sources=len(final),characters=chars,
                    subquery_results=[tags(g) for g in groups])
                print(f"  k={depth:2}  hits={hits}  sources={len(final)}  chars={chars}")
                if depth==5:
                    actual=dict(top5=[tags(g) for g in groups],selected=selected,
                                pruned=tags(removed),sources=len(final),characters=chars)
                    for field,value in actual.items():
                        if value!=ref[field]:
                            drift.append(dict(id=key,mode=mode,field=field,
                                              expected=ref[field],actual=value))
            details.append(dict(id=key,mode=mode,traces=traces,depths=depths))
    summary={mode:{str(k):[r["id"] for r in details if r["mode"]==mode and
                          r["depths"][str(k)]["complete"]] for k in DEPTHS}
             for mode in ("automatic","manual")}
    ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/datetime.now().strftime("decomposition_depth_%Y%m%d_%H%M%S_%f.json")
    with path.open("x",encoding="utf-8") as f:
        json.dump(dict(reference=args.report.name,summary=summary,replay_drift=drift,
            unique_queries=len(cache),details=details,
            note="Known anchor coverage only. Extra depth backfills after the production five. "
                 "No generated answers or answer quality scores."),f,indent=2)
    print("Saved",path)
    if drift:
        raise SystemExit("Depth 5 drift detected. Inspect replay_drift before comparing.")
    print("Depth 5 matched. Complete evidence by depth:",summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,default=ROOT/"auto_decomposition_20270101_235911_935257.json")
    p.add_argument("--doc-id",action="append",default=[],metavar="CODE=UUID")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=p.parse_args()
    rows,gold=prepare(args.report)
    if args.run:
        run(args,rows,gold)
    else:
        print("Input and merge checks passed. Use --run for live retrieval.")


if __name__=="__main__":
    main()
