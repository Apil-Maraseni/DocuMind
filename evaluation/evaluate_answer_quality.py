"""Aggregate reviewed scores without calling a model. Run from the DocuMind root."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local_answers"
DEFAULT = LOCAL / "final_answers_v2" / "v1" / "all_results.json"
GRADES = ROOT / "answer_quality_grades.json"
DIMENSIONS = ("correctness", "completeness", "faithfulness", "citation_correctness")
FLAGS = ("unsupported_claim", "unnecessary_refusal")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fingerprint(row):
    fields = ("id", "question", "answer", "sources", "top5", "reference_answer",
              "key_points", "grading_note", "evidence_sets", "supporting_chunks")
    data = {k:row[k] for k in fields}
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",",":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def index(rows):
    by_id = {r["id"]:r for r in rows}
    if len(rows)!=75 or set(by_id)!={f"Q{i:02}" for i in range(1,76)}:
        raise ValueError("Expected Q01 through Q75 exactly once")
    return by_id


def validate(answers, grades):
    for key, g in grades.items():
        if fingerprint(answers[key]) != g["sha256"]:
            raise ValueError(f"{key} changed. Review this answer again before scoring.")
        for name in DIMENSIONS:
            if type(g[name]) not in (int,float) or g[name] not in (0,0.5,1):
                raise ValueError(f"{key} invalid {name}")
        if any(type(g[k]) is not bool for k in (*FLAGS,"human_reviewed")):
            raise ValueError(f"{key} expected boolean flags")
        if not g["reason"].strip():
            raise ValueError(f"{key} missing grading rationale")


def summarize(rows):
    out = {"count":len(rows)}
    for name in DIMENSIONS:
        out[name] = {"mean":mean(r[name] for r in rows),
                     "full":sum(r[name]==1 for r in rows),
                     "partial":sum(r[name]==0.5 for r in rows),
                     "zero":sum(r[name]==0 for r in rows)}
    for name in FLAGS:
        out[name] = [r["id"] for r in rows if r[name]]
    out["deductions"] = [r["id"] for r in rows if any(r[n]<1 for n in DIMENSIONS)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT)
    parser.add_argument("--grades", type=Path, default=GRADES)
    parser.add_argument("--inspect", type=str.upper, help="Show a question, evidence and review")
    parser.add_argument("--require-reviewed", action="store_true", help="Require human review of every row")
    args = parser.parse_args()
    answers = index(read(args.results)["details"])
    sheet = read(args.grades)
    grades = index(sheet["grades"])
    validate(answers,grades)
    if args.inspect:
        key = args.inspect
        if key not in answers:
            parser.error("Use Q01 through Q75")
        a = answers[key]
        for field in ("question","answer","reference_answer","key_points","grading_note"):
            print(field, a[field])
        for s in a["sources"]:
            print("Source",s["source_number"],"chunk",s["chunk_index"],"pages",s["pages"])
            print(s["content"])
        print(json.dumps(grades[key],indent=2,ensure_ascii=False))
        return
    rows = [grades[k] for k in sorted(grades)]
    reviewed = sum(r["human_reviewed"] for r in rows)
    if args.require_reviewed and reviewed!=75:
        parser.error(f"Only {reviewed}/75 marked human-reviewed")
    status = "human_reviewed" if reviewed==75 else "provisional"
    stats = summarize(rows)
    print(status, "| Human-reviewed", reviewed, "/ 75")
    for name in DIMENSIONS:
        s = stats[name]
        print(f"{name:24} {s['mean']:.2%} | full {s['full']} partial {s['partial']} zero {s['zero']}")
    for flag in FLAGS:
        print(flag,stats[flag])
    for key in stats["deductions"]:
        print(key,grades[key]["reason"])
    report = dict(status=status,human_reviewed=reviewed,summary=stats,
                  rubric=sheet["rubric"],grades=rows)
    LOCAL.mkdir(parents=True,exist_ok=True)
    path = LOCAL/f"answer_quality_v2_{status}.json"
    if path.resolve() in (args.results.resolve(),args.grades.resolve()):
        parser.error("Output would overwrite an input")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    tmp.replace(path)
    print("Saved",path)


if __name__=="__main__":
    main()
