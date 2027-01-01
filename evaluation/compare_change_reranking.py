"""Phase 3 offline reranking experiment. No answer generation.
Run from the DocuMind root. Only load trusted local DocuMind pickle caches.
"""
import argparse
import calendar
from datetime import datetime
import json
from pathlib import Path
import re
from uuid import UUID

LOCAL = Path(__file__).resolve().parent / ".local_answers/unseen_v1"
MONTH = "|".join(calendar.month_name[1:])
PERIOD = re.compile(r"\b(" + MONTH + r")\b", re.I)
COMPARISON = re.compile(r"\b(?:from|since|versus|vs\.?|compared (?:to|with))\s+(" + MONTH + r")\b", re.I)
CHANGE = re.compile(r"\b(?:change|changed|rise|rose|fall|fell|increase|decrease|decline|drop|grow)\b", re.I)
TREND = re.compile(r"\b(?:unchanged|held(?: steady)?|remained(?: stable)?|rose|fell|increased|decreased|declined|dropped|grew|stayed|was stable|did not change)\b", re.I)
VALUE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?\s*(?:%|percent\b|million\b|billion\b|points?\b)",re.I)
STOP = set("a an the how much many what was were is are it did does do that this and or in for of at by from since compared to with versus vs change changed rise rose fall fell increase decrease decline drop grow overall total its has have had between month previous last".split())


def intent(question):
    q = question.lower()
    periods = PERIOD.findall(q)
    comparison = COMPARISON.search(q)
    if len(periods) != 2 or not comparison or not CHANGE.search(q):
        return None
    if comparison[1] != periods[1] or re.search(r"\d", q):
        return None
    months = [m.lower() for m in calendar.month_name[1:]]
    if (months.index(periods[0]) - months.index(periods[1])) % 12 != 1:
        return None
    terms = [w for w in re.findall(r"[a-z]+", q) if w not in STOP and w not in months]
    if not 1 <= len(terms) <= 4:
        return None
    return periods[0], terms


def match(text, spec):
    month, terms = spec
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        low = sentence.lower()
        if month not in PERIOD.findall(low):
            continue
        # Keep the metric, direction and value together. Ignore subgroup lists.
        if re.search(r"\b(?:among|subgroups?|groups?|respectively|forecast|projected)\b", low):
            continue
        words = set(re.findall(r"[a-z]+", low))
        if not all(w in words for w in terms):
            continue
        for trend in TREND.finditer(low):
            left = low[max(0, trend.start()-75):trend.start()]
            if not all(re.search(r"\b"+w+r"\b", left) for w in terms):
                continue
            if re.search(r"\b(?:not|for|among|excluding)\b", left.split(terms[-1])[-1]):
                continue
            value = VALUE.search(low, trend.end(), trend.end()+48)
            if value and not re.search(r"[;:]",low[trend.end():value.start()]):
                return sentence.strip()
    return None


def propose(question, ranked, original, chunks):
    spec = intent(question)
    if not spec:
        return original, "no trigger", []
    hits = []
    for rank, item in enumerate(ranked[:15], 1):
        i = item["chunk_index"]
        sentence = match(chunks[i]["text"], spec)
        if sentence:
            hits.append(dict(index=i, rank=rank, sentence=sentence))
    if not hits or any(h["index"] in original for h in hits):
        return original, "no additional evidence needed or found", hits
    if len(original) != 5 or any(c.get("table_expanded") for c in ranked[:5]):
        return original, "protected context", hits
    if original != [c["chunk_index"] for c in ranked[:5]]:
        return original, "preserve table selection", hits
    return original[:4]+[hits[0]["index"]], "replace fifth", hits


def check():
    q = "What was December unemployment and did it change from November?"
    spec = intent(q)
    assert spec and spec[1] == ["unemployment"]
    assert match("The unemployment rate held at 3.7 percent in December.", spec)
    assert not match("Among groups, unemployment was unchanged at 3.7% in December.", spec)
    assert not match("In December unemployment for women held at 3.3 percent.", spec)
    assert not match("The unemployment rate held at 3.7 percent in May.", spec)
    assert not intent("How did May sales change from January?")
    assert not intent("How did May sales change from April 2025?")
    assert match("In May inflation fell to 2.4%.", intent("How did May inflation change from April?"))
    print("Rule checks passed.")


def run(args):
    from backend import main as b
    from evaluation.diagnose_unseen_failures import load_document, replay, ids
    from src.table_reconstruction import append_reconstructed_evidence
    rows = json.loads(args.baseline.read_text(encoding="utf-8-sig"))
    expected = {f"{p}{i:02d}" for p in ("BLS","AI","OS") for i in range(1,16)}
    if len(rows) != 45 or {r["id"] for r in rows} != expected:
        raise SystemExit("Expected ALL_full.json with 45 unique questions")
    if b.CANDIDATE_K != 50 or b.FINAL_K != 5:
        raise SystemExit("Expected production depth 50 and final k=5")
    docs, details = {}, []
    for row in rows:
        uid = row["document_id"]
        if str(UUID(uid)) != uid:
            raise ValueError("Invalid document ID")
        if uid not in docs:
            docs[uid] = load_document(b,row)
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)
    for row in sorted(rows,key=lambda r:r["id"]!="BLS02"):
        doc = docs[row["document_id"]]
        query = row["question"]
        pool, ranked, final = replay(b,doc,query,model,ranker)
        prior = ids(final)
        proposed, reason, hits = propose(query,ranked,prior,doc["chunks"])
        lookup = {c["chunk_index"]:c for c in ranked}
        new = final if proposed == prior else final[:4]+[lookup[proposed[-1]]]
        def supplemental(items):
            result = append_reconstructed_evidence(items,b.reconstruction_indexes)
            return [c["text"] for c in result[len(items):]]
        before, after = supplemental(final), supplemental(new)
        diagnostic = dict(id=row["id"], question=query, baseline_match=prior==ids(row["sources"]),
                          original=prior, proposed=proposed, reason=reason, matches=hits,
                          supplemental_count=len(after), supplemental_changed=before!=after)
        if row["id"]=="BLS02":
            diagnostic["evidence_before"] = bool({0,3}.intersection(prior))
            diagnostic["evidence_after"] = bool({0,3}.intersection(proposed))
            diagnostic["candidate_ranks"] = {i:ids(pool).index(i)+1 if i in ids(pool) else None for i in (0,3)}
            diagnostic["reranked_ranks"] = {i:ids(ranked).index(i)+1 if i in ids(ranked) else None for i in (0,3)}
            print("BLS02", prior, "->", proposed)
            for h in hits:
                print("Rank",h["rank"],"chunk",h["index"],h["sentence"])
        details.append(diagnostic)
    changed = [r["id"] for r in details if r["original"]!=r["proposed"]]
    summary = dict(replayed=len(details),changed=changed,
                   baseline_drift=[r["id"] for r in details if not r["baseline_match"]],
                   table_changes=[r["id"] for r in details if r["supplemental_changed"]],
                   table_sources=[r["id"] for r in details if r["supplemental_count"]],
                   bls02_evidence_before=details[0]["evidence_before"],
                   bls02_evidence_after=details[0]["evidence_after"])
    print(json.dumps(summary,indent=2))
    LOCAL.mkdir(parents=True,exist_ok=True)
    path=LOCAL/datetime.now().strftime("change_reranking_%Y%m%d_%H%M%S_%f.json")
    with path.open("x",encoding="utf-8") as f:
        json.dump(dict(summary=summary,details=details),f,indent=2,ensure_ascii=False)
    print("Saved",path)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,default=LOCAL/"ALL_full.json")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    check()
    if not args.check:
        run(args)
