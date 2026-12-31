"""DocuMind generation pilot. Run from the project root with
python -m evaluation.generate_evaluation_answers

Uses the production /ask handler in this process. No running server needed.
The local report contains PDF excerpts. Keep it out of version control.
"""
import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PILOT = ("Q01", "Q15", "Q20", "Q36", "Q72")
LOCAL = HERE / ".local_answers"
CACHE = LOCAL / "cache"
REPORT = LOCAL / "pilot_results.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Generated excerpts and model responses should stay local.
    ignore = LOCAL / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n", encoding="utf-8")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                   encoding="utf-8")
    tmp.replace(path)


def digest(data):
    encoded = json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def questions(ids):
    dataset = read(HERE / "dataset_expanded.json")
    if dataset["document"] != "Sample.pdf":
        raise ValueError("Expected Sample.pdf in dataset_expanded.json")
    result = []
    for qid in ids:
        matches = [r for r in dataset["questions"] if r["id"] == qid]
        if len(matches) != 1 or not matches[0]["question"].strip():
            raise ValueError(f"Missing, duplicate or empty question: {qid}")
        # Only the question text goes into the production request.
        result.append((qid, matches[0]["question"].strip()))
    return result


def select_document(api, wanted):
    matches = [d for d in api.documents.values()
               if d["filename"].casefold() == "sample.pdf"
               and (wanted is None or d["document_id"] == wanted)]
    if len(matches) != 1:
        choices = [d["document_id"] for d in matches]
        raise ValueError(f"Expected one Sample.pdf. Matching IDs: {choices}. "
                         "Use --document-id ID for duplicates or check saved documents.")
    doc = matches[0]
    chunks = doc["chunks"]
    if len(chunks) != 147:
        raise ValueError("Expected the 147-chunk benchmark document.")
    export = HERE / "sample_chunks.json"
    if export.exists():
        rows = read(export)
        if len(rows) != len(chunks) or any(
            r["chunk_index"] != i or r["text"] != chunks[i]["text"]
            or r["pages"] != chunks[i].get("pages", []) for i, r in enumerate(rows)
        ):
            raise ValueError("Saved document differs from sample_chunks.json. Check document ID.")
    did = doc["document_id"]
    if did not in api.context_indexes or did not in api.table_indexes:
        raise ValueError("Missing contextual or table index for Sample.pdf.")
    return doc


def configuration(api, doc, model):
    settings = api.health_check()["retrieval"]
    expected = dict(candidate_k_per_document=40, final_k=5, query_expansion=False,
                    contextual_enrichment=True, table_header_enrichment=True,
                    table_evidence_expansion=True)
    if any(settings.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected Strategy E with depth 40 and final_k 5.")
    paths = [ROOT / "backend/main.py", *sorted((ROOT / "src").glob("*.py")), Path(__file__)]
    return dict(version=api.APP_VERSION, model=model, retrieval=settings,
                document=doc["filename"], document_id=doc["document_id"],
                document_hash=digest([(c["text"], c.get("pages", [])) for c in doc["chunks"]]),
                code_hash=digest([(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
                                  for p in paths]))


def run_one(api, qid, question, did):
    # Instrument only this standalone process. Always restore original functions.
    generate = api.generate_answer
    retrieve = api.retrieve_candidates
    evidence = []
    timing = {}

    def timed_retrieve(*args, **kwargs):
        timing["start"] = time.perf_counter()
        return retrieve(*args, **kwargs)

    def timed_generate(query, chunks):
        retrieval_end = time.perf_counter()
        timing["retrieval"] = retrieval_end - timing["start"]
        if not chunks or any(c["document_id"] != did for c in chunks):
            raise ValueError("Unexpected source document or empty context")
        for n, c in enumerate(chunks, 1):
            evidence.append(dict(source_number=n, document_id=did, filename=c["filename"],
                                 chunk_index=int(c["chunk_index"]), pages=c.get("pages", []),
                                 text=c["text"], rerank_score=c.get("rerank_score"),
                                 outside_candidate_pool=c.get("outside_candidate_pool", False)))
        start = time.perf_counter()
        answer = generate(query, chunks)
        timing["generation"] = time.perf_counter() - start
        return answer

    request = api.QuestionRequest(question=question, document_ids=[did])
    with patch.object(api, "retrieve_candidates", timed_retrieve), \
         patch.object(api, "generate_answer", timed_generate):
        start = time.perf_counter()
        response = api.ask_question(request)
        elapsed = time.perf_counter() - start

    answer = response["answer"].strip()
    if not answer:
        raise ValueError("Empty answer")
    if [(s["document_id"], s["chunk_index"]) for s in response["sources"]] != [
        (s["document_id"], s["chunk_index"]) for s in evidence
    ]:
        raise ValueError("Citation order differs from generation context")
    # Extract explicitly numbered citations only. This does not grade faithfulness.
    cited = sorted({int(x) for x in re.findall(r"\bSource\s*#?\s*(\d+)\b", answer, re.I)})
    return dict(id=qid, question=question, answer=answer, sources=evidence,
                cited_source_numbers=cited,
                invalid_source_numbers=[n for n in cited if not 1 <= n <= len(evidence)],
                retrieval_seconds=timing["retrieval"],
                generation_seconds=timing["generation"], total_seconds=elapsed,
                generated_at=datetime.now(timezone.utc).isoformat())


def error_code(exc):
    # /ask wraps provider errors in HTTP 500 and preserves their original cause.
    while exc.__cause__ is not None:
        exc = exc.__cause__
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return type(exc).__name__, str(code or "unknown")


async def pilot(args, rows):
    from backend import main as api
    from src.answer_generator import GEMINI_MODEL

    async with api.lifespan(api.app):
        doc = select_document(api, args.document_id)
        config = configuration(api, doc, GEMINI_MODEL)
        print(f"Using {config['document']} ({doc['document_id']}) | {GEMINI_MODEL}")
        report = dict(configuration=config, requested=[i for i, _ in rows],
                      details=[], errors=[], complete=False)
        last_end = None
        hits = 0
        for qid, question in rows:
            key = digest([config, qid, question])
            path = CACHE / (key + ".json")
            cached = path.exists() and not args.refresh
            if cached:
                result = read(path)
                if (result["id"] != qid or result["question"] != question
                        or not result["answer"].strip() or result["cache_key"] != key):
                    raise ValueError(f"Invalid cache for {qid}. Use --refresh with --ids {qid}.")
                hits += 1
            else:
                for attempt in range(args.retries + 1):
                    if last_end is not None:
                        await asyncio.sleep(max(0, args.delay - (time.monotonic() - last_end)))
                    print(f"{qid} | generating (attempt {attempt+1})", flush=True)
                    try:
                        result = run_one(api, qid, question, doc["document_id"])
                    except Exception as exc:
                        kind, code = error_code(exc)
                        if code in {"429", "503"} and attempt < args.retries:
                            wait = 60 * (2 ** attempt)
                            print(f"Provider {code}. Waiting {wait}s before retry.")
                            await asyncio.sleep(wait)
                            continue
                        report["errors"].append(dict(id=qid, error=kind, code=code))
                        save(REPORT, report)
                        print(f"Stopped at {qid}: {kind} ({code}). Check backend logs. "
                              "Rerun without --refresh to resume.", file=sys.stderr)
                        return 1
                    last_end = time.monotonic()
                    result["cache_key"] = key
                    save(path, result)
                    break
            report["details"].append(dict(result, cache_hit=cached))
            report["complete"] = len(report["details"]) == len(rows)
            save(REPORT, report)
            ids = [s["chunk_index"] for s in result["sources"]]
            print(f"{qid} | {'cached' if cached else 'new'} | chunks {ids} | "
                  f"retrieval {result['retrieval_seconds']:.3f}s | "
                  f"generation {result['generation_seconds']:.3f}s")
            if result["invalid_source_numbers"]:
                print("Out-of-range citations:", result["invalid_source_numbers"])
            if not result["cited_source_numbers"]:
                print("No explicit numbered citation found. Review the answer.")
            if args.show_answers:
                print(result["answer"], "\n")
        print(f"Completed {len(rows)} | cache hits {hits} | new {len(rows)-hits}")
        print("Local report:", REPORT)
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", choices=PILOT, default=PILOT)
    parser.add_argument("--document-id")
    parser.add_argument("--show-answers", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="List questions without loading models")
    parser.add_argument("--refresh", action="store_true", help="Regenerate selected cached answers")
    parser.add_argument("--delay", type=float, default=5, help="Seconds between new answers")
    parser.add_argument("--retries", type=int, choices=(0, 1, 2), default=0,
                        help="Extra attempts for 429/503. May incur extra API usage.")
    args = parser.parse_args()
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be finite and nonnegative")
    rows = questions(dict.fromkeys(args.ids))
    if args.dry_run:
        for qid, question in rows:
            print(qid, question)
        return 0
    return asyncio.run(pilot(args, rows))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Completed answers remain cached.", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Pilot failed: {exc}") from exc
