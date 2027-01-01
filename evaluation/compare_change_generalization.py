"""Offline paired retrieval test. Run python -m evaluation.compare_change_generalization --run
Use only trusted local DocuMind caches. No Gemini requests or production edits.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from uuid import UUID
from evaluation.compare_change_reranking import intent, propose

LOCAL = Path(__file__).resolve().parent / ".local_answers/unseen_v1"
# Each tuple lists alternative known supporting chunks, not exhaustive relevance labels.
# None marks a negative control. It is never scored as a retrieval miss.
GROUPS = {
    "overall": [
        ("How did the December unemployment rate change from November?", (0,3)),
        ("Did overall unemployment change in December compared with November?", (0,3)),
        ("What was the December unemployment rate and did it change versus November?", (0,3)),
        ("Was the jobless rate different in December than in November?", (0,3)),
        ("Compared to November, how did unemployment change in December?", (0,3)),
    ],
    "employment": [
        ("How did December nonfarm payroll employment change from November?", (0,6)),
        ("How did government employment change in December from November?", (8,)),
        ("Did health care employment rise in December compared to November?", (8,)),
        ("How did December temporary help employment change from November?", (11,)),
        ("How did December average hourly earnings change from November?", (11,)),
    ],
    "subgroups": [
        ("How did unemployment for adult men change in December from November?", (4,)),
        ("Did unemployment for adult women change in December compared with November?", (4,)),
        ("How did December unemployment change from November for teenagers?", (4,)),
        ("Did unemployment change for Asians in December versus November?", (4,)),
        ("How did unemployment for Hispanics change in December from November?", (4,)),
    ],
    "other_metrics": [
        ("How did the December labor force participation rate change from November?", (4,)),
        ("How did the December employment-population ratio change from November?", (4,)),
        ("Did long-term unemployment change in December from November?", (4,)),
        ("How did the number of discouraged workers change in December from November?", (6,)),
        ("Did December employment change from November for people working part time for economic reasons?", (5,)),
    ],
    "missing": [
        ("How did December unemployment in Kathmandu change from November?", None),
        ("How did December payrolls at DocuMind change from November?", None),
        ("Did December unemployment for astronauts change from November?", None),
        ("How did December unemployment change from November in 2030?", None),
        ("How did December employment for violinists change from November?", None),
    ],
    "controls": [
        ("What percentage of unemployed people were long-term unemployed in December?", (4,)),
        ("What was the December unemployment rate for adult women?", (4,)),
        ("How many unemployed people were there in December?", (3,)),
        ("What was the average hourly wage for private nonfarm employees in December?", (11,)),
        ("How many months in Table A showed no revision?", (15,)),
    ],
}


def cases():
    return [dict(id=f"{group}_{i}", group=group, query=q, known=gold)
            for group, pairs in GROUPS.items() for i,(q,gold) in enumerate(pairs,1)]


def summarize(rows):
    scored = [r for r in rows if r["known"] is not None]
    return dict(n=len(rows), triggers=sum(r["trigger"] for r in rows),
                changed=sum(r["changed"] for r in rows), scored=len(scored),
                before=sum(r["before"] for r in scored), after=sum(r["after"] for r in scored),
                gains=[r["id"] for r in scored if r["after"] and not r["before"]],
                losses=[r["id"] for r in scored if r["before"] and not r["after"]],
                review=[r["id"] for r in rows if r["changed"] or r["table_changed"]])


def run(args, tests):
    from backend import main as b
    from evaluation.diagnose_unseen_failures import load_document, replay, ids
    from src.table_reconstruction import append_reconstructed_evidence
    baseline = json.loads(args.baseline.read_text(encoding="utf-8-sig"))
    row = next(r for r in baseline if r["id"] == "BLS02")
    if str(UUID(row["document_id"])) != row["document_id"]:
        raise SystemExit("Bad document identifier")
    doc = load_document(b,row)
    chunks = doc["chunks"]
    if doc["filename"] != "empsit_01052024.pdf" or len(chunks)!=444:
        raise SystemExit("Expected the original 444-chunk December report")
    if b.CANDIDATE_K != 50 or b.FINAL_K != 5 or not b.ENABLE_TABLE_RECONSTRUCTION:
        raise SystemExit("Expected depth 50, top five and Strategy H enabled")
    # Guard against shifted indices even when the chunk count is unchanged.
    markers = {0:"3.7 percent",3:"3.7 percent",4:"11.9 percent",5:"4.2 million",
               6:"346,000",8:"52,000",11:"34.27",15:"remaining 10 months"}
    for i,needle in markers.items():
        if needle not in chunks[i]["text"]:
            raise SystemExit(f"Verify chunk {i} before scoring. Missing {needle!r}")
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)
    _,_,original = replay(b,doc,row["question"],model,ranker)
    if ids(original)!=ids(row["sources"]):
        raise SystemExit("BLS02 baseline changed. Inspect retrieval before comparing.")
    results = []
    for n,t in enumerate(tests,1):
        q = t["query"]
        pool, ranked, final = replay(b,doc,q,model,ranker)
        before = ids(final)
        after, reason, matches = propose(q,ranked,before,chunks)
        changed = before != after
        if changed:
            promoted = next(c for c in ranked if c["chunk_index"]==after[-1])
            new = final[:4]+[promoted]
        else:
            new = final
        def supplements(items):
            expanded = append_reconstructed_evidence(items,b.reconstruction_indexes)
            return [c["text"] for c in expanded[len(items):]]
        s0,s1 = supplements(final),supplements(new)
        def hit(indices):
            return None if t["known"] is None else bool(set(indices).intersection(t["known"]))
        result = dict(**t, trigger=bool(intent(q)), changed=changed, reason=reason,
                      matches=matches, original=before, proposed=after, before=hit(before),
                      after=hit(after), pool_hit=hit(ids(pool)), table_changed=s0!=s1,
                      promoted_text=chunks[after[-1]]["text"] if changed else None,
                      removed_text=chunks[before[-1]]["text"] if changed else None)
        results.append(result)
        if changed or n%5==0:
            print(f"[{n}/30] {t['id']} {reason}",flush=True)
    report = dict(document=doc["filename"], summary=summarize(results),
                  groups={g:summarize([r for r in results if r["group"]==g]) for g in GROUPS},
                  negative_promotions=[r["id"] for r in results if r["known"] is None and r["changed"]],
                  table_changes=[r["id"] for r in results if r["table_changed"]],
                  metric="Known supporting chunk present in first five. Manual review required for every swap.",
                  details=results)
    print(json.dumps({k:v for k,v in report.items() if k not in ("details","groups")},indent=2))
    LOCAL.mkdir(parents=True,exist_ok=True)
    path = LOCAL / datetime.now().strftime("change_generalization_%Y%m%d_%H%M%S_%f.json")
    with path.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
    print("Saved",path)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,default=LOCAL/"ALL_full.json")
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    tests=cases()
    if len({t["query"] for t in tests})!=30 or any(len(p)!=5 for p in GROUPS.values()):
        raise SystemExit("Question set failed validation")
    for group,pairs in GROUPS.items():
        print(group, "rule triggers",sum(bool(intent(q)) for q,_ in pairs),"/ 5")
    if args.run:
        run(args,tests)
    else:
        print("Validated 30 unique questions. Add --run for local retrieval.")
