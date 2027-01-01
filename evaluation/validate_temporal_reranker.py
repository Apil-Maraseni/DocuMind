"""Offline Strategy B regression validation. Run from the DocuMind project root.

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
            verify(build_sources([promoted]) == build_sources([candidate]),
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


def run(args, tests, unseen):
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
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)
    details = []
    for n,t in enumerate(tests,1):
        doc = docs[t["filename"]]
        _, ranked, final = replay(b,doc,t["query"],model,ranker)
        r = validate_case(t,doc,ranked,final,b.reconstruction_indexes,
                          append_reconstructed_evidence,b.build_sources)
        if t["id"] == "BLS02":
            other = loaded["cpi"]
            if apply_temporal_reranking(t["query"],ranked,final,[doc,other]) != final:
                r["errors"].append("multi-document guard failed")
        details.append(r)
        if r["changed"] or r["errors"]:
            print(t["id"],r["original"],"->",r["actual"],r["errors"],flush=True)
        elif n%10==0:
            print(f"{n}/{len(tests)}",flush=True)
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
    summary["passed"] = (all(not r["errors"] for r in details) and
                         summary["known_evidence"] == dict(scored=37,before=33,after=37))
    LOCAL.mkdir(parents=True,exist_ok=True)
    path = LOCAL/datetime.now().strftime("validation_temporal_%Y%m%d_%H%M%S_%f.json")
    with path.open("x",encoding="utf-8") as stream:
        json.dump(dict(summary=summary,details=details),stream,indent=2)
    print(json.dumps(summary,indent=2))
    print("Saved",path)
    if not summary["passed"]:
        raise SystemExit("FAIL: inspect mismatches before backend integration.")
    print("PASS: 48 temporal and 45 unseen retrieval cases.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--temporal",type=Path,default=LOCAL/"temporal_final_20270101_222438_073476.json")
    p.add_argument("--changes",type=Path,default=LOCAL/"change_reranking_20270101_220845_631849.json")
    p.add_argument("--baseline",type=Path,default=LOCAL/"ALL_full.json")
    p.add_argument("--cpi-id",help="CPI upload UUID if more than one copy exists")
    p.add_argument("--check",action="store_true",help="Check reports and parser only")
    args=p.parse_args()
    tests, unseen=prepare(args)
    print("Validated saved inputs: 48 temporal + 45 unseen.")
    if not args.check:
        run(args,tests,unseen)


if __name__=="__main__":
    main()
