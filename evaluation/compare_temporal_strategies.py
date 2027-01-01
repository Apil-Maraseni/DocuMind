"""Frozen three-way retrieval comparison. No generation or production changes.
Run from the project root. Use only your own trusted DocuMind pickle caches.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
from uuid import UUID

from evaluation.compare_change_generalization import cases
from evaluation.compare_change_reranking import PERIOD, intent, propose

LOCAL = Path(__file__).resolve().parent / ".local_answers/unseen_v1"
EMP = "empsit_01052024.pdf"
CPI = "cpi_01112024.pdf"
PREFIX = re.compile(r"^\s*(?:compared\s+(?:to|with)|versus|vs\.?)\s+("
                     + PERIOD.pattern + r")\s*,?\s+(.+?)\s*[?.!]*$", re.I)
# Independent scoring anchors from the archived December 2023 CPI release.
# These patterns are never passed to the retriever, ranker or selection rule.
METRICS = [
    ("food index", "food index", "increased", "0.2", [1,3]),
    ("shelter index", "shelter index", "increased", "0.5", [3]),
    ("medical care index", "medical care index", "rose", "0.6", [4]),
    ("motor vehicle insurance index", "motor vehicle insurance index", "increased", "1.5", [4]),
    ("fuel oil index", "fuel oil index", "decreased", "5.5", [3]),
    ("prescription drugs index", "prescription drugs index", "fell", "0.4", [4]),
]
NEGATIVES = [
    "Compared to November, how did the food index change in December in Kathmandu?",
    "Compared with November, how did December shelter prices change for astronauts?",
    "Compared to November, how did the December food index change in 2030?",
    "How did December medical care prices change from November for DocuMind employees?",
    "Compared with November, how did the December food index change in Nepal?",
    "How did December fuel oil prices change from November in Pokhara?",
]
LABELS = ("baseline", "A", "B")


def normalize(q):
    # B changes only the order of a leading comparison phrase for the rule.
    # The neural models always receive the original question.
    if intent(q) or len(PERIOD.findall(q)) != 2:
        return q
    m = PREFIX.fullmatch(q)
    if not m:
        return q
    candidate = f"{m.group(3)} from {m.group(1)}?"
    return candidate if intent(candidate) else q


def suite():
    rows = [dict(t, dataset="employment") for t in cases()]
    for i, (metric, phrase, verb, value, pages) in enumerate(METRICS,1):
        for order, q in [
            ("direct", f"How did the December {metric} change from November?"),
            ("reverse", f"Compared with November, how did the {metric} change in December?"),
        ]:
            rows.append(dict(id=f"CPI{i:02}_{order}", dataset="cpi", group=order,
                             query=q, metric=metric, anchor=[phrase,verb,value,pages]))
    for i,q in enumerate(NEGATIVES,1):
        rows.append(dict(id=f"NEG{i:02}",dataset="cpi",group="missing",query=q,known=None))
    return rows


def anchor_ids(chunks, anchor):
    phrase, verb, value, pages = anchor
    pattern = re.compile(r"\b"+re.escape(phrase)+r"\s+"+verb+r"\s+"+
                         re.escape(value)+r"\s*(?:percent\b|%)[, ]+in December\b", re.I)
    return [i for i,c in enumerate(chunks) if set(c["pages"]).intersection(pages)
            and pattern.search(" ".join(c["text"].split()))]


def check(rows):
    if len(rows)!=48 or len({r["query"] for r in rows})!=48:
        raise ValueError("Unexpected dataset")
    for r in rows:
        q = r["query"]
        if r["group"]=="reverse" or r["id"]=="overall_5":
            assert not intent(q) and intent(normalize(q)), q
        if intent(q):
            assert normalize(q)==q
    for q in ["Compared to June, how did inflation change in December?",
              "Compared with November, how did unemployment change in December 2030?"]:
        assert normalize(q)==q
    for metric, phrase, verb, val, pages in METRICS:
        c = dict(text=f"The {phrase} {verb} {val} percent in December.",pages=pages)
        assert anchor_ids([c],(phrase,verb,val,pages))==[0]
        assert not anchor_ids([dict(c,text=c["text"].replace("December","November"))],
                              (phrase,verb,val,pages))
    for dataset in ("employment","cpi"):
        part=[r for r in rows if r["dataset"]==dataset]
        print(dataset,len(part),"A triggers",sum(bool(intent(r["query"])) for r in part),
              "B triggers",sum(bool(intent(normalize(r["query"]))) for r in part))


def load_docs(b, args):
    import pickle
    from evaluation.diagnose_unseen_failures import load_document
    old=json.loads(args.baseline.read_text(encoding="utf-8-sig"))
    row=next(r for r in old if r["id"]=="BLS02")
    if str(UUID(row["document_id"])) != row["document_id"]:
        raise ValueError("Invalid cached ID")
    emp=load_document(b,row)
    if emp["filename"] != EMP or len(emp["chunks"])!=444:
        raise SystemExit("Unexpected employment cache. Check the original upload.")
    candidates=[]
    for path in b.DOCUMENTS_DIR.glob("*.pkl"):
        if args.cpi_id and path.stem!=args.cpi_id:
            continue
        with path.open("rb") as stream:
            d=pickle.load(stream)
        if isinstance(d,dict) and d.get("filename","").casefold()==CPI:
            candidates.append(d)
    if len(candidates)!=1:
        raise SystemExit(f"Upload exactly one {CPI} or specify --cpi-id UUID. Found "
                         +str([d.get("document_id") for d in candidates]))
    cpi=candidates[0]
    if (not cpi["chunks"] or len(cpi["chunks"])!=len(cpi["embeddings"])
            or cpi["document_id"]==emp["document_id"]):
        raise ValueError("Invalid CPI cache")
    b.register_document(cpi)
    return {"employment":emp,"cpi":cpi},row


def summarize(rows):
    scored=[r for r in rows if r.get("known")]
    stats={"total":len(rows),"scored":len(scored),
           "unresolved":[r["id"] for r in rows if r.get("known")==[]]}
    for label in LABELS:
        def hits(r, k):
            return bool(set(r["known"]).intersection(r["top"][k]))
        changed=[r for r in rows if r["top"][label]!=r["top"]["baseline"]]
        stats[label]=dict(hits=sum(hits(r,label) for r in scored),
            changed=[r["id"] for r in changed],
            gains=[r["id"] for r in scored if hits(r,label) and not hits(r,"baseline")],
            losses=[r["id"] for r in scored if hits(r,"baseline") and not hits(r,label)],
            negative_swaps=[r["id"] for r in changed if r.get("known") is None],
            table_changes=[r["id"] for r in rows if label in r["table_changes"]])
    return stats


def run(args, rows):
    from backend import main as b
    from evaluation.diagnose_unseen_failures import replay, ids
    from src.table_reconstruction import append_reconstructed_evidence
    if (b.CANDIDATE_K,b.FINAL_K,b.ENABLE_TABLE_RECONSTRUCTION)!=(50,5,True):
        raise SystemExit("Expected depth 50, top five and Strategy H")
    docs,old=load_docs(b,args)
    for r in rows:
        if "anchor" in r:
            r["known"]=anchor_ids(docs["cpi"]["chunks"],r["anchor"])
            if r["group"]=="direct":
                print(r["metric"],"known chunks",r["known"] or "UNRESOLVED")
    if args.inspect:
        return
    model=b.load_embedding_model()
    ranker=b.CrossEncoder(b.RERANKER_NAME)
    if ids(replay(b,docs["employment"],old["question"],model,ranker)[2])!=ids(old["sources"]):
        raise SystemExit("Original BLS02 ranking changed. Check baseline before comparing.")
    for n,r in enumerate(rows,1):
        doc=docs[r["dataset"]]
        q=r["query"]
        pool,ranked,final=replay(b,doc,q,model,ranker)
        original=ids(final)
        lookup={c["chunk_index"]:c for c in ranked}
        lookup.update({c["chunk_index"]:c for c in final})
        def extras(indices):
            selected=[lookup[i] for i in indices]
            return [c["text"] for c in append_reconstructed_evidence(
                selected,b.reconstruction_indexes)[len(selected):]]
        base_extra=extras(original)
        r.update(top={"baseline":original},table_changes=[],diagnostics={},
                 pool_hit=bool(set(r["known"]).intersection(ids(pool))) if r["known"] else None)
        for label,rule_q in (("A",q),("B",normalize(q))):
            after,reason,hits=propose(rule_q,ranked,original,doc["chunks"])
            r["top"][label]=after
            info=dict(trigger=bool(intent(rule_q)),rule_query=rule_q,reason=reason,matches=hits)
            if after!=original:
                if extras(after)!=base_extra:
                    r["table_changes"].append(label)
                info.update(removed=lookup[original[-1]]["text"],promoted=lookup[after[-1]]["text"])
            r["diagnostics"][label]=info
        if n%6==0 or r["top"]["B"]!=original:
            print(f"{n}/48",r["id"],r["top"],flush=True)
    summary={k:summarize([r for r in rows if r["dataset"]==k]) for k in docs}
    report=dict(summary=summary, documents={k:v["filename"] for k,v in docs.items()},
                scope="Known evidence hit in top 5. Negative swaps need manual review. No answer grading.",
                details=rows)
    LOCAL.mkdir(exist_ok=True,parents=True)
    path=LOCAL/datetime.now().strftime("temporal_final_%Y%m%d_%H%M%S_%f.json")
    with path.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps(summary,indent=2))
    print("Saved",path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,default=LOCAL/"ALL_full.json")
    p.add_argument("--cpi-id")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--inspect",action="store_true",help="Locate known evidence without loading rankers")
    mode.add_argument("--run",action="store_true")
    args=p.parse_args()
    rows=suite()
    check(rows)
    if args.run or args.inspect:
        run(args,rows)
    else:
        print("Offline checks passed. Use --inspect or --run.")
