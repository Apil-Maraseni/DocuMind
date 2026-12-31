"""Generate answers for the 75 original v2 questions. Defaults to a free preview.
Run from DocuMind root with python -m evaluation.generate_final_answers --help.
"""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local_answers"
PILOT = ["Q01","Q15","Q20","Q36","Q72"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
        separators=(",",":")).encode()).hexdigest()


def questions(args):
    data = read(ROOT/"dataset_v2.json")
    rows = data["questions"]
    ids = {q["id"] for q in rows}
    if (data["version"]!=2 or data["document"].lower()!="sample.pdf" or
        len(rows)!=75 or ids!={f"Q{i:02}" for i in range(1,76)}):
        raise ValueError("Expected Sample.pdf with Q01-Q75 in dataset_v2.json")
    wanted = set(PILOT if args.pilot else args.ids or ids)
    if wanted-ids:
        raise ValueError(f"Unknown IDs {wanted-ids}")
    return [q for q in rows if q["id"] in wanted]


def load_pipeline(document_id):
    from backend import main as b
    from evaluation.compare_table_budget import select_document
    from src import answer_generator as generator
    from src.table_enricher import MAX_EXPANDED_CHUNKS_PER_TABLE
    if ((b.CANDIDATE_K,b.FINAL_K,MAX_EXPANDED_CHUNKS_PER_TABLE)!=(50,5,3)
            or not b.ENABLE_CONTEXT_ENRICHMENT or not b.ENABLE_TABLE_ENRICHMENT):
        raise SystemExit("Expected depth 50, top 5, contextual enrichment and Strategy G")
    doc = select_document(b.DOCUMENTS_DIR,document_id)
    b.register_document(doc)
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)
    print("Using",doc["filename"],doc["document_id"],generator.GEMINI_MODEL)

    def retrieve(text):
        pool = b.retrieve_candidates(text,[doc],model)
        pool = b.enrich_candidates(pool,b.context_indexes)
        pool = b.enrich_table_candidates(pool,b.table_indexes)
        ranked = b.rerank_candidates(text,pool,ranker)
        return b.expand_table_evidence(ranked_candidates=ranked,selected_documents=[doc],
            table_indexes=b.table_indexes,context_indexes=b.context_indexes,final_k=5)

    return generator,doc["document_id"],retrieve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run",action="store_true",help="Allow Gemini generation")
    mode.add_argument("--dry-run",action="store_true",help="Preview only (default)")
    mode.add_argument("--check-cache",action="store_true",help="Run retrieval and check exact cache matches without generation")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pilot",action="store_true")
    selection.add_argument("--ids",nargs="+",type=str.upper)
    parser.add_argument("--document-id")
    parser.add_argument("--show-answers",action="store_true")
    parser.add_argument("--max-new",type=int,help="Limit generation attempts per invocation")
    parser.add_argument("--tag",default="v1",help="Use a new tag for an independent run")
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+",args.tag) or (args.max_new is not None and args.max_new<0):
        parser.error("Use a simple tag and a nonnegative limit")
    rows = questions(args)
    folder = LOCAL/"final_answers_v2"/args.tag
    selection_name = "pilot" if args.pilot else ("subset_"+digest(sorted(args.ids))[:10] if args.ids else "all")
    report = folder/(selection_name+"_results.json")
    print("Selected",len(rows),"| tag",args.tag)
    if not args.run and not args.check_cache:
        for q in rows:
            if q["id"] in PILOT or args.ids:
                print(q["id"],q["question"])
        print("Preview only. Use --check-cache for exact counts or --run to generate.")
        return

    from evaluation.evaluate_evidence_coverage import score
    g, doc_id, retrieve = load_pipeline(args.document_id)
    config = g.get_generation_config().model_dump(mode="json",exclude_none=True)
    code_hash = hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest()
    prior_path = LOCAL/"evidence_coverage_ALL.json"
    prior = {}
    if prior_path.exists():
        prior = {(r["id"],r["query"]):r["top5"] for r in read(prior_path)["details"] if r["variant"]==0}
    settings = dict(document_id=doc_id,document="Sample.pdf",dataset_version=2,
                    model=g.GEMINI_MODEL,generator_sha256=code_hash,depth=50,final_k=5,strategy="G")
    details = []
    hits = attempts = new = pending = 0
    if args.run:
        folder.mkdir(parents=True,exist_ok=True)
        if not (folder/".gitignore").exists():
            (folder/".gitignore").write_text("*\n",encoding="utf-8")

    for n,q in enumerate(rows,1):
        key,text = q["id"],q["question"]
        start = time.perf_counter()
        chunks = retrieve(text)
        retrieval = time.perf_counter()-start
        ids = [int(c["chunk_index"]) for c in chunks]
        sources = g.build_context(chunks)
        if len(sources)!=5 or len(set(ids))!=5 or any(c["document_id"]!=doc_id for c in chunks):
            raise SystemExit(f"{key} unexpected evidence. Stopping before generation.")
        # Keep references and annotation data entirely out of the model input.
        fingerprint = digest([settings,config,text,ids,sources,g.build_prompt(text,sources)])
        path = folder/"cache"/key/(fingerprint+".json")
        cached = path.exists()
        if cached:
            record = read(path)
            if record["fingerprint"]!=fingerprint or not record["answer"].strip():
                raise ValueError(f"Invalid cache entry {path}")
            hits+=1
        elif args.check_cache or (args.max_new is not None and attempts>=args.max_new):
            pending+=1
            print(key,"pending")
            continue
        else:
            attempts+=1
            print(f"[{n}/{len(rows)}] {key} generating",flush=True)
            start = time.perf_counter()
            try:
                answer = g.generate_answer(text,chunks)
            except Exception as exc:
                raise SystemExit(f"{key} failed ({type(exc).__name__}). Earlier answers saved. Resume with the same command.") from exc
            seconds = time.perf_counter()-start
            if not isinstance(answer,str) or not answer.strip():
                raise SystemExit(f"{key} empty response. Resume with the same command.")
            record = dict(fingerprint=fingerprint,answer=answer.strip(),generation_seconds=seconds)
            save(path,record)
            new+=1
        answer = record["answer"]
        cited = sorted({int(i) for i in re.findall(r"\bSource\s*#?\s*(\d+)\b",answer,re.I)})
        evidence = score(ids,q["evidence_sets"],q.get("supporting_chunks",[]))
        expected = prior.get((key,text))
        details.append(dict(id=key,question=text,**record,cached=cached,
            retrieval_seconds=retrieval,top5=ids,
            matches_prior_top5=expected==ids if expected is not None else None,
            sources=[dict(s,chunk_index=i) for i,s in zip(ids,sources)],
            cited_numbers=cited,invalid_source_numbers=[i for i in cited if not 1<=i<=5],
            evidence=evidence,reference_answer=q["reference_answer"],key_points=q["key_points"],
            grading_note=q.get("grading_note"),evidence_sets=q["evidence_sets"],
            supporting_chunks=q.get("supporting_chunks",[])))
        print(key,"cached" if cached else "new",ids,evidence["status"],flush=True)
        if args.show_answers:
            print(answer)
    print(f"Selected {len(rows)} | cached {hits} | new {new} | pending {pending}")
    if args.check_cache or not details:
        return
    summary = dict(selected=len(rows),completed=len(details),cache_hits=hits,new=new,pending=pending,
        mean_retrieval_seconds=mean(r["retrieval_seconds"] for r in details),
        mean_original_generation_seconds=mean(r["generation_seconds"] for r in details),
        no_numbered_citation=[r["id"] for r in details if not r["cited_numbers"]],
        invalid_source_numbers=[r["id"] for r in details if r["invalid_source_numbers"]],
        changed_top5=[r["id"] for r in details if r["matches_prior_top5"] is False],
        no_prior_comparison=[r["id"] for r in details if r["matches_prior_top5"] is None])
    if pending:
        report = report.with_name(report.stem+"_partial.json")
    save(report,dict(settings=settings,summary=summary,details=details))
    print(json.dumps(summary,indent=2))
    print("Saved",report)


if __name__=="__main__":
    main()
