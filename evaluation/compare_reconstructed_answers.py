"""Compare saved G answers with new H answers. No calls without --run."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

LOCAL = Path(__file__).resolve().parent / ".local_answers" / "unseen_v1"
KEYS = ("BLS09", "BLS10", "BLS11")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def key(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def inputs(path):
    report = read(path)
    baseline = {r["id"]:r for r in read(path.parent / "ALL_full.json")}
    rows = {r["id"]:r for r in report["results"]}
    result = []
    for name in KEYS:
        old, r = baseline[name], rows[name]
        check(old["document_id"] == r["document_id"] and old["question"] == r["question"]
              and old["document_id"] == baseline[KEYS[0]]["document_id"], name+" mismatch")
        g = [dict(source_number=i, chunk_index=s["chunk_index"], pages=s["pages"])
             for i,s in enumerate(old["sources"],1)]
        check(len(g)==5 and g==r["G"]==r["H"][:5] and len(r["H"])==6, name+" source mismatch")
        extra = r["H"][5]
        check(extra["source_number"]==6 and extra["text"].strip() and extra["pages"]
              and len(extra["text"])==r["added_chars"], name+" invalid supplement")
        check(all(s["document_id"]==r["document_id"] and s["filename"]==r["filename"]
                  for s in old["sources"]), name+" unexpected source document")
        if name != "BLS10":
            check(r["revision_verified"] is True, name+" unverified revision")
        result.append((old,r))
    check(len({key(r["H"][5]) for _,r in result})==1,"Different supplements")
    return result


def run(pairs, folder):
    from backend import main as b
    from evaluation.diagnose_unseen_failures import load_document, replay
    from src import answer_generator as ag

    doc = load_document(b, pairs[0][0])
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)
    plan = []
    for old,r in pairs:
        name = r["id"]
        _,_,final = replay(b,doc,r["question"],model,ranker)
        check(len(final)==5 and all(c["chunk_index"]==s["chunk_index"]
              and list(c["pages"])==s["pages"] and c["document_id"]==r["document_id"]
              for c,s in zip(final,r["G"])), name+" replay differs. No calls made.")
        extra = r["H"][5]
        chunks = list(final)+[dict(filename=r["filename"],pages=extra["pages"],text=extra["text"])]
        context = ag.build_context(chunks)
        check(len(context)==6, name+" missing source text")
        payload = ag.build_prompt(r["question"],context)
        fingerprint = key([ag.GEMINI_MODEL,ag.GENERATION_TEMPERATURE,ag.SYSTEM_INSTRUCTION,payload])
        plan.append((old,r,chunks,context,folder/(name+"_"+fingerprint+".json")))
    folder.mkdir(parents=True,exist_ok=True)
    results = []
    for old,r,chunks,context,cache in plan:
        if cache.exists():
            answer = read(cache)["answer"]
        else:
            print("Generating",r["id"],flush=True)
            time.sleep(5)
            answer = ag.generate_answer(r["question"],chunks)
            check(answer and answer.strip(),"Empty response. Rerun to resume.")
            save(cache,dict(answer=answer))
        refs = [int(n) for n in re.findall(r"\bsource\s+(\d+)",answer,re.I)]
        results.append(dict(id=r["id"],question=r["question"],reference=old["reference"],
                            saved_G=old["answer"],new_H=answer,sources=context,
                            origin_chunks=r["H"][5]["chunk_indices"],cited_numbers=refs,
                            invalid_numbers=[n for n in refs if not 1<=n<=6]))
        print(r["id"],answer)
    output = folder/("answers_GH_"+key(results)[:12]+".json")
    save(output,dict(model=ag.GEMINI_MODEL,temperature=ag.GENERATION_TEMPERATURE,
                     prompt_hash=key(ag.SYSTEM_INSTRUCTION),results=results))
    print("Saved",output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,default=LOCAL/"reconstruction_GH_20270101_141307_415747.json")
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    pairs=inputs(args.report)
    print("Validated",", ".join(KEYS))
    if args.run:
        run(pairs,args.report.parent/"reconstructed_answers")
    else:
        print("Input check only. Add --run for retrieval replay and up to 3 new generations.")
