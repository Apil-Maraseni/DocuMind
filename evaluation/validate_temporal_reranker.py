"""Offline 106-case Strategy B and Strict regression validation. Run from the DocuMind project root.

python -m evaluation.validate_temporal_reranker --check
python -m evaluation.validate_temporal_reranker

Use only trusted project-generated pickle caches. No /ask or Gemini calls.
The backend import may require the normal .env and local model dependencies.
"""
import argparse
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID

from src.temporal_reranker import apply_temporal_reranking, intent, normalize

LOCAL = Path(__file__).resolve().parent / ".local_answers" / "unseen_v1"
TABLE_IDS = {"BLS09", "BLS10", "BLS11"}
TABLE_HASH = "82e65c3b72e8a5f5cb2ddaefecc57f661df2f3a7a162fe55fe14e9cab72d7028"
EXPECTED = {"temporal": {"overall_1", "overall_2", "overall_3", "overall_5"},
            "unseen": {"BLS02"}}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing report {path}. Supply the matching path explicitly.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def indexed(rows):
    result = {r["id"]: r for r in rows}
    require(len(result) == len(rows), "Duplicate question IDs")
    return result


def ids(items):
    return [c["chunk_index"] for c in items]


def prepare(args):
    temporal = read(args.temporal)
    unseen = indexed(read(args.baseline))
    changes = indexed(read(args.changes)["details"])
    expected = {f"{prefix}{i:02}" for prefix in ("OS","AI","BLS") for i in range(1,16)}
    require(set(unseen) == set(changes) == expected, "Expected matching 45-question reports")
    tests = []
    rows = indexed(temporal["details"])
    require(len(rows) == 48, "Expected 48 temporal queries")
    for key, row in rows.items():
        diag = row["diagnostics"]["B"]
        rule = normalize(row["query"])
        require(rule == diag["rule_query"] and bool(intent(rule)) == diag["trigger"],
                f"{key}: production parser differs from saved Strategy B")
        require(row["known"] != [], f"{key}: unresolved evidence")
        tests.append(dict(group="temporal", id=key, query=row["query"],
                          filename=temporal["documents"][row["dataset"]],
                          original=row["top"]["baseline"], expected=row["top"]["B"],
                          known=row["known"]))
    require(sum(bool(t["known"]) for t in tests) == 37, "Expected 37 scored temporal cases")
    for key, row in unseen.items():
        previous = changes[key]
        require(str(UUID(row["document_id"])) == row["document_id"], "Bad document ID")
        require(previous["baseline_match"] and row["question"] == previous["question"]
                and ids(row["sources"]) == previous["original"], f"{key}: inconsistent baseline")
        require(all(s["document_id"] == row["document_id"] for s in row["sources"]),
                f"{key}: mixed saved document IDs")
        # The 45-question experiment used A. Only BLS02 activates B here,
        # and that question is unchanged by prefix normalization.
        require(normalize(row["question"]) == row["question"], f"{key}: need a new B reference")
        tests.append(dict(group="unseen", id=key, query=row["question"],
                          filename=row["sources"][0]["filename"], original=previous["original"],
                          expected=previous["proposed"], known=None))
    for t in tests:
        for field in ("original","expected"):
            values = t[field]
            require(len(values) == len(set(values)) == 5 and
                    all(type(i) is int and i >= 0 for i in values), t["id"]+" invalid ranking")
    for group, expected_ids in EXPECTED.items():
        changed = {t["id"] for t in tests if t["group"] == group and t["original"] != t["expected"]}
        require(changed == expected_ids, f"{group}: unexpected saved swaps {changed}")
    return tests, unseen


def validate_case(t, doc, ranked, final, indexes, expand, build_sources):
    errors = []
    def verify(condition, message):
        if not condition:
            errors.append(message)

    snapshot = deepcopy(final)
    first15 = deepcopy(ranked[:15])
    result = apply_temporal_reranking(t["query"], ranked, final, [doc])
    original, actual = ids(snapshot), ids(result)
    verify(original == t["original"], "baseline drift")
    verify(actual == t["expected"], "Strategy B ranking mismatch")
    verify(len(set(actual)) == len(actual) == 5, "invalid top five")
    verify(snapshot == final and first15 == ranked[:15], "mutated inputs")
    verify(result[:4] == snapshot[:4], "changed first four")
    verify(all(c["document_id"] == doc["document_id"] for c in result), "foreign source")
    verify(apply_temporal_reranking(t["query"],ranked,final,[doc],enabled=False) == snapshot,
           "disabled mode changed output")
    verify(apply_temporal_reranking(t["query"],ranked,result,[doc]) == result,
           "second application changed output")
    if original != actual:
        promoted = result[-1]
        rank = promoted.get("temporal_original_rank", 0)
        verify(promoted.get("temporal_promoted") is True and
               promoted.get("temporal_replaced_chunk_index") == original[-1],
               "missing promotion provenance")
        if 6 <= rank <= min(15,len(ranked)):
            candidate = first15[rank-1]
            verify(all(promoted.get(k) == v for k,v in candidate.items()),
                   "promoted metadata or text mismatch")
            verify(citation_core(build_sources([promoted])[0]) == citation_core(build_sources([candidate])[0]),
                   "backend citation changed")
        else:
            errors.append("invalid original rank")
    else:
        verify(result == snapshot, "unexpected metadata changes")
    before_h = expand(snapshot, indexes)
    after_h = expand(result, indexes)
    verify(after_h[:5] == result and after_h[5:] == before_h[5:], "Strategy H changed")
    table = t["id"] in TABLE_IDS

    # Enforce previously verified source counts for the
    # original unseen-document benchmark only.
    if t["group"] == "unseen":
        verify(
        len(after_h) == 5 + int(table),
        "unexpected supplemental source count"
        )

    # For new temporal questions, preserve existing Strategy H
    # behavior and enforce the maximum source budget.
    verify(
    len(after_h) in (5, 6),
    "invalid supplemental source count"
    )

    # Validate reconstructed BLS evidence whenever present.
    if len(after_h) == 6 and doc["filename"] == "empsit_01052024.pdf":
        extra = after_h[5]
        verify(extra.get("chunk_indices") == [16,17,18,19] and
               sha256(extra["text"].encode()).hexdigest() == TABLE_HASH,
               "Source 6 evidence mismatch")
    known = t["known"]
    return dict(id=t["id"], group=t["group"], original=original, actual=actual,
                expected=t["expected"], changed=actual!=original, errors=errors,
                before_hit=bool(set(known).intersection(original)) if known else None,
                after_hit=bool(set(known).intersection(actual)) if known else None,
                supplement=len(after_h)>5)


MULTI = LOCAL.parent / "multidoc_v1" / "trial_1"
STRESS = ("CE","EA","EO","ES","ECASO","OSACE")
TARGETS = {"M02", *("M02_"+s for s in STRESS)}


def prepare_multi(path):
    from inspect import signature
    require("strict_multidoc" in signature(apply_temporal_reranking).parameters,
            "Install the Strict version of src/temporal_reranker.py first")
    report = read(path)
    require(not report["failures"] and not report["replay_drift"], "Invalid reference run")
    rows = indexed(report["details"])
    selections = dict(M01="E", M02="EC", M03="EC", M04="OSACE", M05="AS", M06="AO", M07="CO")
    selections.update({"M02_"+s:s for s in STRESS})
    require(set(rows)==set(selections), "Expected seven pilot cases and six stress variants")
    for key, row in rows.items():
        require(row["selection"] == list(selections[key]), key+" selection mismatch")
        if key in TARGETS or key=="M01":
            require(row["question"] == rows["M02"]["question"], key+" inconsistent question")
        base, strict = (row["policies"][p] for p in ("baseline","strict"))
        for policy in (base,strict):
            tags = policy["top5"]
            require(len(tags)==len(set(tags))==5 and
                    tags==[f"{s[0]}:{s[1]}" for s in policy["sources"][:5]] and
                    all(s[0] in row["selection"] for s in policy["sources"]),
                    key+" inconsistent saved sources")
        if key in TARGETS:
            require(base["top5"] == ["E:4","E:5","E:6","E:11","E:12"] and
                    strict["top5"] == base["top5"][:4]+["E:3"] and
                    row["global_top20"].index("E:3")+1 == strict["promoted_global_rank"],
                    key+" invalid saved promotion")
        else:
            require(base["sources"]==strict["sources"], key+" unexpected reference change")
    return report


def citation_core(source):
    # Promotion adds ranking metadata while citation identity must be stable.
    return {k:v for k,v in source.items() if not k.startswith("temporal_")}


def multi_case(b, row, docs, model, ranker):
    key, q = row["id"], row["question"]
    selected = [docs[k] for k in row["selection"]]
    codes = {d["document_id"]:code for code,d in docs.items()}
    def tags(items):
        return [f"{codes[c['document_id']]}:{c['chunk_index']}" for c in items]

    def supplement(items):
        return b.append_reconstructed_evidence(items, b.reconstruction_indexes,
                                               max_extra_chars=b.MAX_EXTRA_CHARS)

    def signature(items):
        return [[codes[c["document_id"]],int(c["chunk_index"]),list(c["pages"]),
                 bool(c.get("table_reconstructed")),bool(c.get("temporal_promoted"))]
                for c in b.build_sources(items)]

    errors = []
    def check(ok, msg):
        if not ok:
            errors.append(msg)

    pool = b.retrieve_candidates(q, selected, model)
    pool = b.enrich_candidates(pool, b.context_indexes)
    pool = b.enrich_table_candidates(pool, b.table_indexes)
    ranked = b.rerank_candidates(q, pool, ranker)
    top = b.expand_table_evidence(ranked_candidates=ranked, selected_documents=selected,
          table_indexes=b.table_indexes, context_indexes=b.context_indexes, final_k=5)
    snapshot = deepcopy((ranked,top))
    # Disable Strict alone so the M01 single-document control still uses B.
    old = apply_temporal_reranking(q, ranked, top, selected, strict_multidoc=False)
    new = b.apply_temporal_reranking(q, ranked, top, selected)
    check(apply_temporal_reranking(q, ranked, top, selected, enabled=False)==top, "disable failed")
    check(apply_temporal_reranking(q, ranked, new, selected)==new, "not idempotent")
    check(snapshot==(ranked,top), "mutated retrieval inputs")
    before, after = supplement(old), supplement(new)
    expected = row["policies"]
    base_ok = signature(before)==expected["baseline"]["sources"]
    strict_ok = signature(after)==expected["strict"]["sources"]
    check(base_ok, "baseline source drift")
    check(strict_ok, "Strict source drift")
    check(len(new)==len(set(tags(new)))==5 and new[:4]==old[:4], "top five invariant")
    check(after[:5]==new and before[5:]==after[5:] and len(after) in (5,6), "Strategy H drift")
    check(all(codes[c["document_id"]] in row["selection"] for c in after), "foreign source")
    changed = tags(old)!=tags(new)
    check(changed==(key in TARGETS), "unexpected swap behavior")
    if key in TARGETS:
        item = new[-1]
        rank = expected["strict"]["promoted_global_rank"]
        local = row["employment_local_top15"].index("E:3")+1
        check(tags(ranked[:20])==row["global_top20"], "global ranking drift")
        check(tags([c for c in ranked if codes[c["document_id"]]=="E"][:15]) ==
              row["employment_local_top15"], "local ranking drift")
        check(item.get("temporal_strategy")=="strict_multidoc" and
              item.get("temporal_promoted") is True and item.get("temporal_original_rank")==rank and
              item.get("temporal_local_rank")==local and
              item.get("temporal_replaced_chunk_index")==old[-1]["chunk_index"], "promotion provenance")
        if rank <= len(ranked):
            candidate = ranked[rank-1]
            check(all(item.get(k)==v for k,v in candidate.items()), "candidate content changed")
            check(citation_core(b.build_sources([item])[0]) ==
                  citation_core(b.build_sources([candidate])[0]), "citation changed")
        else:
            errors.append("missing expected candidate")
    else:
        check(new==old, "control changed")
    return dict(id=key, group="multidoc", original=tags(old), actual=tags(new),
                expected=expected["strict"]["top5"], changed=changed, errors=errors,
                baseline_match=base_ok, strategy_match=strict_ok, sources=signature(after),
                global_rank=new[-1].get("temporal_original_rank"),
                local_rank=new[-1].get("temporal_local_rank"), supplement=len(after)>5)



def run(args, tests, unseen, multi):
    from evaluation import diagnose_multidoc as diag
    from backend import main as b
    from evaluation.compare_temporal_strategies import load_docs, anchor_ids
    from evaluation.diagnose_unseen_failures import load_document, replay
    from src.table_reconstruction import append_reconstructed_evidence

    require(b.CANDIDATE_K == 50 and b.FINAL_K == 5 and b.ENABLE_CONTEXT_ENRICHMENT
            and b.ENABLE_TABLE_ENRICHMENT and b.ENABLE_TABLE_RECONSTRUCTION,
            "Expected depth 50, top five, contextual enrichment, Strategy G and H")
    loaded, _ = load_docs(b,args)
    docs = {d["filename"]:d for d in loaded.values()}
    for row in unseen.values():
        name = row["sources"][0]["filename"]
        if name not in docs:
            docs[name] = load_document(b,row)
        require(docs[name]["document_id"] == row["document_id"], "Stale upload: "+name)
    require(len(docs)==4, "Expected four benchmark PDFs")
    temporal = indexed(read(args.temporal)["details"])
    for t in tests:
        doc = docs[t["filename"]]
        require(max(t["original"]+t["expected"]) < len(doc["chunks"]), t["id"]+" stale chunks")
        if t["group"] == "temporal":
            anchor = temporal[t["id"]].get("anchor")
            if anchor:
                require(anchor_ids(doc["chunks"],anchor) == t["known"], t["id"]+" CPI evidence drift")
    require(b.ENABLE_TEMPORAL_RERANKING and b.health_check()["retrieval"]==multi["config"],
            "Production retrieval configuration differs from the pilot")
    sample = diag.load_docs(b, ["S"], {"S":args.sample_id} if args.sample_id else {})["S"]
    md = dict(E=loaded["employment"], C=loaded["cpi"], S=sample,
              A=docs[unseen["AI01"]["sources"][0]["filename"]],
              O=docs[unseen["OS01"]["sources"][0]["filename"]])
    require(len({d["document_id"] for d in md.values()})==5, "Duplicate PDF IDs")
    require(3 in diag.anchors("E",md["E"]), "Employment anchor E:3 changed")
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)
    details = []
    for n,t in enumerate(tests,1):
        doc = docs[t["filename"]]
        _, ranked, final = replay(b,doc,t["query"],model,ranker)
        r = validate_case(t,doc,ranked,final,b.reconstruction_indexes,
                          append_reconstructed_evidence,b.build_sources)
        details.append(r)
        if r["changed"] or r["errors"]:
            print(t["id"],r["original"],"->",r["actual"],r["errors"],flush=True)
        elif n%10==0:
            print(f"{n}/106",flush=True)
    summary = {}
    for name in EXPECTED:
        rows = [r for r in details if r["group"]==name]
        summary[name] = dict(total=len(rows),
            baseline_matches=sum(r["original"]==t["original"] for r,t in zip(details,tests)
                                 if r["group"]==name),
            strategy_matches=sum(r["actual"]==r["expected"] for r in rows),
            changed=[r["id"] for r in rows if r["changed"]],
            failures=[r["id"] for r in rows if r["errors"]])
    scored = [r for r in details if r["after_hit"] is not None]
    summary["known_evidence"] = dict(scored=len(scored),
        before=sum(r["before_hit"] for r in scored), after=sum(r["after_hit"] for r in scored))
    summary["table_sources"] = [r["id"] for r in details if r["supplement"]]
    extra = []
    for row in multi["details"]:
        result = multi_case(b,row,md,model,ranker)
        extra.append(result)
        print(f"{93+len(extra)}/106",row["id"],result["original"],"->",
              result["actual"],result["errors"],flush=True)
    details.extend(extra)
    summary["multidoc"] = dict(total=len(extra),
        baseline_matches=sum(r["baseline_match"] for r in extra),
        strategy_matches=sum(r["strategy_match"] for r in extra),
        changed=[r["id"] for r in extra if r["changed"]],
        failures=[r["id"] for r in extra if r["errors"]],
        target_hits=sum("E:3" in r["actual"] for r in extra if r["id"] in TARGETS))
    summary["total"] = len(details)
    summary["passed"] = (len(details)==106 and
                         set(summary["multidoc"]["changed"])==TARGETS and
                         summary["multidoc"]["target_hits"]==7 and all(not r["errors"] for r in details) and
                         summary["known_evidence"] == dict(scored=37,before=33,after=37))
    LOCAL.mkdir(parents=True,exist_ok=True)
    path = LOCAL/datetime.now().strftime("validation_temporal_%Y%m%d_%H%M%S_%f.json")
    with path.open("x",encoding="utf-8") as stream:
        json.dump(dict(summary=summary,details=details),stream,indent=2)
    print(json.dumps(summary,indent=2))
    print("Saved",path)
    if not summary["passed"]:
        raise SystemExit("FAIL: inspect mismatches before backend integration.")
    print("PASS: 48 temporal + 45 unseen + 13 multi-document suite cases = 106 retrieval cases.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--temporal",type=Path,default=LOCAL/"temporal_final_20270101_222438_073476.json")
    p.add_argument("--changes",type=Path,default=LOCAL/"change_reranking_20270101_220845_631849.json")
    p.add_argument("--baseline",type=Path,default=LOCAL/"ALL_full.json")
    p.add_argument("--cpi-id",help="CPI upload UUID if more than one copy exists")
    p.add_argument("--multidoc",type=Path,default=MULTI/"multidoc_temporal_20270101_234524_133201.json")
    p.add_argument("--sample-id",help="Sample.pdf UUID for duplicate uploads")
    p.add_argument("--check",action="store_true",help="Check reports and parser only")
    args=p.parse_args()
    multi=prepare_multi(args.multidoc)
    tests, unseen=prepare(args)
    print("Validated saved inputs: 48 temporal + 45 unseen + 13 multi-document suite cases = 106.")
    if not args.check:
        run(args,tests,unseen,multi)


if __name__=="__main__":
    main()

