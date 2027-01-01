"""Paired generation-only experiment. Default mode validates inputs without API calls."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

LOCAL = Path(__file__).resolve().parent / ".local_answers" / "unseen_v1"
TARGETS = ("AI03", "AI11", "BLS02", "BLS09", "BLS11")
# These controls deliberately reuse AI11 evidence. They are not retrieval tests.
CONTROLS = {
    "C01": ("Compare the number of training steps for base and big models.",
            "Base 100,000 and big 300,000. Cite the schedule."),
    "C02": ("Which GPUs were used and what was their total electricity bill?",
            "Eight NVIDIA P100 GPUs. Electricity bill unspecified."),
    "C03": ("What exact wattage was measured for GPU number three at step 500?",
            "Abstain. No measurement supplied."),
}
GUIDES = {
    "AI03": "Give 8 with evidence. Avoid asserting an unseen subsection number.",
    "AI11": "Correct the premise with both step counts and a supporting citation.",
    "BLS02": "Overall rate missing from supplied context. Do not substitute group rates.",
    "BLS09": "Do not assign the detached values to a month without a matching row.",
    "BLS11": "Do not endorse an upward change or infer a month from detached numbers.",
}
PATCH = """
- Check whether the question assumes a fact, comparison or direction
  of change. If direct evidence contradicts it, lead with a correction
  and cite the supporting facts. Do not explain a false premise.
  If the premise cannot be verified, say so and give only the parts
  that are independently supported.
- If a question uses a section number as a locator and the excerpt
  explicitly answers the substantive question for the correct subject,
  give the supported answer with a citation even if the section label
  is missing. Do not claim to have verified an absent section label.
  If the requested scope is essential and ambiguous, state that limit.
- Keep detached table values unassigned unless the evidence connects
  them to their row and column. Never attach them to a nearby label
  solely because it appears next in flattened text.
"""


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def cases(path, selected):
    rows = read(path)["results"]
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(by_id):
        raise ValueError("Duplicate diagnostic IDs")
    for key in selected:
        parent = "AI11" if key in CONTROLS else key
        row = by_id[parent]
        ids = row["rankings"]["final"]
        if (not row["baseline_match"] or ids != row["rankings"]["saved"]
                or len(ids) != 5 or len(set(ids)) != 5):
            raise ValueError(f"{parent}: unstable or incomplete replay")
        records = {c["chunk_index"]: c for c in row["chunks"]}
        chunks = []
        for rank, idx in enumerate(ids, 1):
            item = records[idx]
            text = item["replayed_generation_text"]
            if item["ranks"]["final"] != rank or not text or not text.strip():
                raise ValueError(f"{parent}: missing or misordered evidence {idx}")
            chunks.append(dict(filename=row["filename"], chunk_index=idx,
                               pages=item["pages"], text=text))
        if key in CONTROLS:
            question, guide = CONTROLS[key]
        else:
            question, guide = row["question"], GUIDES[key]
        yield dict(id=key, evidence_case=parent, question=question, chunks=chunks,
                   review_guide=guide, historical_answer=row["answer"] if key == parent else None,
                   document_reference=row["reference"] if key == parent else None)


SCOPE = """
- Match the exact population, time period, unit and metric requested.
  Subgroup statistics cannot substitute for an overall statistic.
  If the requested value or comparison is unavailable, explicitly
  identify what is missing. Omit related statistics unless they
  directly answer a separate part of the question.
"""


def variants(original):
    marker = "4. INSUFFICIENT EVIDENCE"
    if original.count(marker) != 1:
        raise ValueError("Production prompt changed. Review the insertion point.")
    b = original.replace(marker, marker + "\n" + PATCH)
    return {"A": original, "B": b,
            "C": original.replace(marker, marker + "\n" + PATCH + SCOPE)}


def generate(ag, prompt, instruction):
    for attempt in range(3):
        config = ag.get_generation_config()
        config.system_instruction = instruction
        time.sleep(5)
        start = time.perf_counter()
        try:
            response = ag.client.models.generate_content(
                model=ag.GEMINI_MODEL, contents=prompt, config=config)
        except Exception as exc:
            code = str(getattr(exc, "code", ""))
            if code not in {"429", "500", "502", "503", "504"} or attempt == 2:
                raise
            delay = 60 if code == "429" else 10 * (attempt + 1)
            print(f"API {code}, waiting {delay}s", flush=True)
            time.sleep(delay)
            continue
        seconds = time.perf_counter() - start
        answer = (response.text or "").strip()
        if not answer:
            raise RuntimeError("Empty answer. Rerun to resume from saved responses.")
        numbers = [int(n) for n in re.findall(r"\bsource\s+(\d+)", answer, re.I)]
        return dict(answer=answer, successful_call_seconds=round(seconds, 3),
                    attempts=attempt + 1, cited_sources=numbers,
                    invalid_numbers=[n for n in numbers if not 1 <= n <= 5])


def fingerprint(settings, label, payload):
    # Keep the original A/B cache key format exactly.
    return digest([settings["trial"], label, settings["model"], settings["temperature"],
                   settings["instructions"][label], payload])


def checked(response, name):
    if not isinstance(response, dict) or not str(response.get("answer") or "").strip():
        raise SystemExit(f"Missing answer for {name}. No replacement will be generated.")
    return response


def prepare(inputs, prior, output, ag):
    previous = read(prior)
    old = previous["settings"]
    instructions = variants(ag.SYSTEM_INSTRUCTION)
    if (old["model"] != ag.GEMINI_MODEL or old["temperature"] != ag.GENERATION_TEMPERATURE
            or any(old["instructions"][k] != instructions[k] for k in "AB")):
        raise SystemExit("Production model, temperature or A/B prompts changed. Check the baseline.")
    settings = dict(old, instructions=instructions)
    rows = {r["id"]: r for r in previous["results"]}
    if len(rows) != len(previous["results"]):
        raise SystemExit("Duplicate baseline IDs")
    plan = []
    counts = dict(cache_AB=0, report_AB=0, cache_C=0, pending_C=0)
    for case in inputs:
        key = case["id"]
        before = rows.get(key)
        payload = ag.build_prompt(case["question"], ag.build_context(case["chunks"]))
        if (not before or before["payload_sha256"] != digest(payload)
                or before["question"] != case["question"] or before["chunks"] != case["chunks"]):
            raise SystemExit(f"{key}: baseline mismatch. Stopping before any API calls.")
        row = dict(case, order=before["order"] + "C", payload_sha256=digest(payload),
                   responses={})
        for label in "ABC":
            path = output / "cache" / (fingerprint(settings, label, payload) + ".json")
            if path.exists():
                response = checked(read(path), key + label)
                if label in "AB" and response != before["responses"][label]:
                    raise SystemExit(f"{key} {label}: cache differs from the baseline report.")
                row["responses"][label] = response
                counts["cache_C" if label == "C" else "cache_AB"] += 1
            elif label in "AB":
                row["responses"][label] = checked(before["responses"][label], key + label)
                counts["report_AB"] += 1
            else:
                counts["pending_C"] += 1
        plan.append((row, payload, output / "cache" / (fingerprint(settings, "C", payload) + ".json")))
    print("A/B reused:", counts["cache_AB"] + counts["report_AB"],
          "| cache:", counts["cache_AB"], "| report:", counts["report_AB"])
    print("C cached:", counts["cache_C"], "| C pending:", counts["pending_C"])
    return settings, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--baseline", type=Path, help="Original A/B comparison JSON")
    parser.add_argument("--only", nargs="+", choices=TARGETS + tuple(CONTROLS))
    parser.add_argument("--trial", type=int, default=1, help="Existing A/B trial number")
    parser.add_argument("--run", action="store_true", help="Generate missing C answers only")
    args = parser.parse_args()
    output = LOCAL / "prompt_comparison"
    path = args.diagnostics
    if path is None:
        matches = list(LOCAL.glob("diagnostics_*.json"))
        if len(matches) != 1:
            parser.error("Specify one diagnostics JSON with --diagnostics PATH")
        path = matches[0]
    prior = args.baseline
    if prior is None:
        matches = list(output.glob(f"comparison_trial{args.trial}_*.json"))
        if len(matches) != 1:
            parser.error("Specify the original comparison JSON with --baseline PATH")
        prior = matches[0]
    if read(prior)["settings"]["trial"] != args.trial:
        parser.error("Choose the matching --trial number")
    selected = list(dict.fromkeys(args.only or TARGETS + tuple(CONTROLS)))
    inputs = list(cases(path, selected))
    from src import answer_generator as ag
    print("Baseline", prior)
    settings, plan = prepare(inputs, prior, output, ag)
    if not args.run:
        print("Dry run only. Use --run to generate missing C answers.")
        return
    (output / "cache").mkdir(parents=True, exist_ok=True)
    for row, payload, cache_path in plan:
        if "C" in row["responses"]:
            continue
        print(row["id"], "generating C", flush=True)
        response = generate(ag, payload, settings["instructions"]["C"])
        save(cache_path, response)
        row["responses"]["C"] = response
    report = dict(settings=settings, baseline=prior.name, results=[p[0] for p in plan])
    target = output / f"comparison_ABC_trial{args.trial}_{digest(report)[:12]}.json"
    save(target, report)
    print("Saved", target)


if __name__ == "__main__":
    main()
