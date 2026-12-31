"""DocuMind 75-question generation. Run from the project root with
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
import statistics
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PILOT = ("Q01", "Q15", "Q20", "Q36", "Q72")
LOCAL = HERE / ".local_answers"
CACHE = LOCAL / "cache"
REPORT = LOCAL / "full_results.json"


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
    paths = [ROOT / "backend/main.py", *sorted((ROOT / "src").glob("*.py"))]
    hashes = [(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]
    config = dict(version=api.APP_VERSION, model=model, retrieval=settings,
                document=doc["filename"], document_id=doc["document_id"],
                document_hash=digest([(c["text"], c.get("pages", [])) for c in doc["chunks"]]),
                code_hash=digest(hashes))
    # Legacy keys included the pilot file itself. Account for Windows and Unix
    # line endings, both with and without a final newline.
    old = [dict(config, code_hash=digest(hashes + [("generate_evaluation_answers.py", h)]))
           for h in PILOT_HASHES]
    return config, old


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


PILOT_HASHES = (
    "7899da3fb04dbeab08d7ed72c66370417fdc51b0e207f6bb21edd0e3bd8276b7",
    "35131d26007e076ec31e04d92f60bf233a0ed69f8bc50b2fb16d839d05dc606e",
    "18444a361e1a1ba7dd4d2d900b9def391157d038b5004dd25fbac8b7a43be73c",
    "2c4204672de685959ba89479f06aedb88a11dfe5badffc8bf6bd71571ffea6e0",
)
ALL = tuple(f"Q{i:02}" for i in range(1, 76))


def cached_result(qid, question, config, old, backup):
    """Use an exact key only. Never match an old answer by question ID alone."""
    configs = [config] + (old if qid in PILOT else [])
    for cfg in configs:
        key = digest([cfg, qid, question])
        path = CACHE / (key + ".json")
        row = read(path) if path.exists() else backup.get(key)
        if row is None:
            continue
        if (row.get("cache_key") != key or row.get("id") != qid
                or row.get("question") != question or not row.get("answer", "").strip()
                or not row.get("sources")
                or any(s["document_id"] != config["document_id"] for s in row["sources"])):
            raise ValueError(f"Invalid cached data for {qid}. Inspect {path}")
        for field in ("retrieval_seconds", "generation_seconds", "total_seconds"):
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"Invalid {field} for {qid}")
        result = dict(row)
        result.pop("cache_hit", None)
        if cfg != config:
            result["pilot_cache_key"] = key
            result["cache_key"] = digest([config, qid, question])
        return result
    return None


def stats(rows):
    summary = {"count": len(rows)}
    if not rows:
        return summary
    for field in ("retrieval_seconds", "generation_seconds", "total_seconds"):
        values = sorted(r[field] for r in rows)
        summary[field] = dict(mean=statistics.mean(values), median=statistics.median(values),
                              p95=values[math.ceil(0.95 * len(values)) - 1])
    summary["no_numbered_citations"] = [r["id"] for r in rows if not r["cited_source_numbers"]]
    summary["invalid_source_numbers"] = [r["id"] for r in rows if r["invalid_source_numbers"]]
    return summary


def checkpoint(report):
    rows = report["details"]
    report["complete"] = len(rows) == len(report["requested"]) and not report["errors"]
    report["cache_hits"] = sum(r["cache_hit"] for r in rows)
    report["generated"] = len(rows) - report["cache_hits"]
    report["summary"] = {
        "overall": stats(rows),
        "new_this_run": stats([r for r in rows if not r["cache_hit"]]),
        "single_chunk": stats([r for r in rows if r["group"] == "single_chunk"]),
        "multi_chunk": stats([r for r in rows if r["group"] == "multi_chunk"]),
    }
    save(REPORT, report)


async def evaluate(args, rows):
    from backend import main as api
    from src.answer_generator import GEMINI_MODEL

    async with api.lifespan(api.app):
        doc = select_document(api, args.document_id)
        config, old = configuration(api, doc, GEMINI_MODEL)
        print(f"Using {doc['filename']} ({doc['document_id']}) | {GEMINI_MODEL}")
        pilot = LOCAL / "pilot_results.json"
        backup = {}
        if pilot.exists():
            saved = read(pilot)
            if saved.get("configuration") in old:
                backup = {r["cache_key"]: r for r in saved["details"]}
        hits = {}
        for qid, question in rows:
            item = cached_result(qid, question, config, old, backup)
            if item is not None:
                hits[qid] = item
        required = [qid for qid, _ in rows if qid in PILOT]
        missing = [qid for qid in required if qid not in hits]
        print("Pilot cache hits:", ", ".join(q for q in required if q in hits) or "none")
        print(f"Selected: {len(rows)} | Cached: {len(hits)} | Remaining: {len(rows)-len(hits)}")
        if missing and not args.allow_missing_pilot:
            raise ValueError("Missing compatible pilot answers: " + ", ".join(missing)
                             + ". No generation started. Check the original cache, document ID "
                               "and project version. Use --allow-missing-pilot only to regenerate missing answers.")
        if args.dry_run:
            print("Preflight complete. No answer generation or cache changes.")
            return 0
        # Use labels only for grouping, never in the model request or its prompt.
        groups = {r["id"]: "multi_chunk" if len(r["relevant_chunks"]) > 1 else "single_chunk"
                  for r in read(HERE / "dataset_expanded.json")["questions"]}
        for result in hits.values():
            path = CACHE / (result["cache_key"] + ".json")
            if not path.exists():
                save(path, result)
        report = dict(configuration=config, requested=[q for q, _ in rows],
                      details=[], errors=[], complete=False)
        last_end = None
        for pos, (qid, question) in enumerate(rows, 1):
            cached = qid in hits
            if cached:
                result = hits[qid]
            else:
                for attempt in range(args.retries + 1):
                    if last_end is not None:
                        await asyncio.sleep(max(0, args.delay - (time.monotonic() - last_end)))
                    print(f"[{pos}/{len(rows)}] {qid} generating (attempt {attempt+1})", flush=True)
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
                        checkpoint(report)
                        print(f"Stopped at {qid}: {kind} ({code}). Rerun to resume.", file=sys.stderr)
                        return 1
                    last_end = time.monotonic()
                    key = digest([config, qid, question])
                    result["cache_key"] = key
                    save(CACHE / (key + ".json"), result)
                    break
            report["details"].append(dict(result, cache_hit=cached, group=groups[qid]))
            checkpoint(report)
            ids = [s["chunk_index"] for s in result["sources"]]
            print(f"{qid} | {'cached' if cached else 'new'} | chunks {ids} | "
                  f"total {result['total_seconds']:.3f}s")
            if args.show_answers:
                print(result["answer"], "\n")
        print("\nFINAL GENERATION SUMMARY")
        print(f"Completed {len(rows)} | cache hits {report['cache_hits']} | new {report['generated']}")
        for name, group in report["summary"].items():
            if group["count"]:
                print(f"{name} ({group['count']}) | mean retrieval {group['retrieval_seconds']['mean']:.3f}s"
                      f" | generation {group['generation_seconds']['mean']:.3f}s"
                      f" | total {group['total_seconds']['mean']:.3f}s"
                      f" | P95 total {group['total_seconds']['p95']:.3f}s")
        overall = report["summary"]["overall"]
        print("No numbered citations:", overall["no_numbered_citations"])
        print("Invalid source numbers:", overall["invalid_source_numbers"])
        print("Local report:", REPORT)
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", choices=ALL, default=ALL)
    parser.add_argument("--document-id")
    parser.add_argument("--show-answers", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Load backend and verify cache without Gemini calls")
    parser.add_argument("--allow-missing-pilot", action="store_true",
                        help="Permit paid generation of missing pilot answers")
    parser.add_argument("--delay", type=float, default=5, help="Seconds between new answers")
    parser.add_argument("--retries", type=int, choices=(0, 1, 2), default=0,
                        help="Extra attempts for 429/503. May incur extra API usage.")
    args = parser.parse_args()
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be finite and nonnegative")
    return asyncio.run(evaluate(args, questions(dict.fromkeys(args.ids))))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Completed answers remain cached.", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Evaluation failed: {exc}") from exc
