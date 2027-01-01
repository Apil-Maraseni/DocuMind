"""Compare saved pilot answers with Strategy E. Default is a free input check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
from datetime import datetime
from evaluation import compare_multidoc_context_budget as budget

ROOT = budget.LOCAL
diag = budget.diag
require = budget.require


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def audit(answer, sources, required):
    refs = set()
    for group in re.findall(r"\bsources?\s*#?\s*(\d+(?:\s*(?:,|and|&)\s*#?\d+)*)", answer, re.I):
        refs.update(map(int, re.findall(r"\d+", group)))
    valid = {n for n in refs if 1 <= n <= len(sources)}
    cited = {sources[n-1]["doc"] for n in valid}
    return dict(cited_numbers=sorted(refs), invalid_numbers=sorted(refs-valid),
                missing_citation_documents=sorted(set(required)-cited),
                cited_chunks=[f"{sources[n-1]['doc']}:{sources[n-1]['chunk']}"
                              for n in sorted(valid)])


def replay(b, docs, model, ranker, row, case):
    selected = [docs[k] for k in row["selection"]]
    codes = {doc["document_id"]: k for k, doc in docs.items()}

    def tags(items):
        return [f"{codes[c['document_id']]}:{c['chunk_index']}" for c in items]

    parts = []
    for part in case["parts"]:
        query = part["query"]
        pool = b.retrieve_candidates(query, selected, model)
        pool = b.enrich_candidates(pool, b.context_indexes)
        pool = b.enrich_table_candidates(pool, b.table_indexes)
        ranked = b.rerank_candidates(query, pool, ranker)
        top = b.expand_table_evidence(ranked_candidates=ranked, selected_documents=selected,
            table_indexes=b.table_indexes, context_indexes=b.context_indexes, final_k=5)
        top = b.apply_temporal_reranking(query, ranked, top, selected)
        require(tags(top) == part["top5"], f"Ranking drift for {query}: {tags(top)}")
        parts.append(top)

    merged, _, removed = budget.combine(parts, "E")
    expected = case["policies"]["E"]
    require(tags(merged) == expected["selected"] and tags(removed) == expected["pruned"],
            row["id"] + " Strategy E selection changed")
    final = b.append_reconstructed_evidence(merged, b.reconstruction_indexes,
                                             max_extra_chars=b.MAX_EXTRA_CHARS)
    require(len(final) == expected["sources"] and
            sum(len(c["text"].strip()) for c in final) == expected["characters"],
            row["id"] + " context length changed")
    sources = []
    for n, c in enumerate(final, 1):
        code = codes[c["document_id"]]
        require(code in row["selection"], "Source outside selection")
        sources.append(dict(number=n, doc=code, filename=docs[code]["filename"],
                            chunk=int(c["chunk_index"]), pages=list(c["pages"]),
                            reconstructed=bool(c.get("table_reconstructed")),
                            fragments=list(c.get("chunk_indices", [c["chunk_index"]]))))
    return final, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=ROOT/"multidoc_pilot_5f12c1873b2e.json")
    parser.add_argument("--budget", type=Path, default=ROOT/"context_budget_20270101_233701_453705.json")
    parser.add_argument("--doc-id", action="append", default=[], metavar="CODE=UUID")
    parser.add_argument("--label", default="v1", help="Change if model/environment settings change")
    mode = parser.add_mutually_exclusive_group()
    for flag in ("check", "dry-run", "replay", "run"):
        mode.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    pilot, report = map(budget.read, (args.pilot, args.budget))
    require(report["config"] == pilot["settings"]["retrieval"], "Retrieval settings mismatch")
    require(not report["replay_drift"] and report["similarity_threshold"] == budget.THRESHOLD,
            "Check budget replay and threshold")
    rows = {r["id"]: r for r in pilot["details"]}
    cases = {r["id"]: r for r in report["details"]}
    keys = ("M03", "M05")
    for key in keys:
        row, case = rows[key], cases[key]
        require(row["answer"].strip() and row["question"] == case["query"], key+" baseline mismatch")
        require(len(case["parts"]) == 2, key+" missing manual split")
        original = [f"{s['doc']}:{s['chunk']}" for s in row["sources"] if not s["reconstructed"]]
        require(original == case["policies"]["baseline"]["selected"], key+" source drift")
        print(key, "baseline cached | E sources", case["policies"]["E"]["sources"])
    if not (args.replay or args.run):
        print("Saved inputs verified. No models loaded or Gemini calls made.")
        return

    from backend import main as b
    from src import answer_generator as generator
    require(b.health_check()["retrieval"] == report["config"], "Backend settings changed")
    codes = sorted({code for k in keys for code in rows[k]["selection"]})
    docs = diag.load_docs(b, codes, dict(x.split("=", 1) for x in args.doc_id))
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)
    version = hashlib.sha256(Path(generator.__file__).read_bytes()).hexdigest()
    plan = []
    # Verify both selections before spending any generation quota.
    for key in keys:
        row = rows[key]
        chunks, sources = replay(b, docs, model, ranker, row, cases[key])
        token = digest([args.label, version, row["question"], sources, [c["text"] for c in chunks]])
        cache = ROOT/"strategy_E_cache"/f"{key}_{token}.json"
        print(key, "replay matched |", "cached" if cache.exists() else "pending")
        plan.append((key, chunks, sources, token, cache))
    if not args.run:
        return

    results = []
    new = 0
    for key, chunks, sources, token, cache in plan:
        row = rows[key]
        hit = cache.exists()
        if hit:
            entry = budget.read(cache)
            require(entry["fingerprint"] == token and entry["answer"].strip(), "Invalid answer cache")
        else:
            if new:
                time.sleep(5)
            print(key, "generating Strategy E", flush=True)
            start = time.perf_counter()
            # Only the original question and selected evidence go to the generator.
            answer = generator.generate_answer(row["question"], chunks)
            elapsed = time.perf_counter() - start
            require(isinstance(answer, str) and answer.strip(), key+" empty response")
            entry = dict(fingerprint=token, answer=answer.strip(), generation_seconds=round(elapsed, 4))
            save(cache, entry)
            new += 1
        required = row["required_documents"]
        checks = audit(entry["answer"], sources, required)
        print("\n", key, row["question"], "\nBaseline:", row["answer"],
              "\nStrategy E:", entry["answer"], "\nCitation checks:", checks)
        for s in sources:
            print(s["number"], s["filename"], "chunk", s["chunk"], "pages", s["pages"])
        results.append(dict(id=key, baseline=row, strategy_E=dict(**entry, sources=sources,
            cache_hit=hit, audit=checks), parts=cases[key]["parts"], review_status="pending"))
    out = ROOT/("multidoc_answers_E_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".json")
    save(out, dict(details=results, baseline_reused=2, new_answers=new, strategy_cache_hits=2-new,
                   label=args.label, generator_sha256=version, pilot=args.pilot.name,
                   budget=args.budget.name, retrieval=report["config"],
                   note="Manual splits. Citation checks do not verify claims or page support. "
                        "Baseline seconds include retrieval. E generation seconds exclude retrieval."))
    print("Baseline reused 2 | new", new, "| E cached", 2-new, "\nSaved", out)


if __name__ == "__main__":
    main()
