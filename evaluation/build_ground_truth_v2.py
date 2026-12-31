"""Build a separate, versioned DocuMind retrieval and answer benchmark."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Each group is sufficient. All members of that group are required.
RULES = {
    "Q02": ([[37],[65,70]], [], "Infer the rationale from terrain and heavy rainfall."),
    "Q03": ([[67]], [], "The river names are all in 67."),
    "Q07": ([[78]], [], "The question asks for meaning, not the formula."),
    "Q09": ([[82]], [133], "133 explains slope cutting only. 82 covers other disturbances too."),
    "Q12": ([[95]], [], "The purpose is explained before the encoding formula."),
    "Q19": ([[123],[128]], [], "Accept explicitly labelled validation ranges or point estimates."),
    "Q20": ([[126]], [], "Section 6.1.7 directly reports the XGBoost SHAP ranking."),
    "Q22": ([[105],[113],[130]], [7], "Map sections list all five labels. The abstract uses Medium for Moderate."),
    "Q33": ([[37],[65,70]], [66], "Terrain and intense monsoon rainfall suffice. Months are optional."),
    "Q34": ([[71],[89]], [], "Both excerpts independently identify ICIMOD."),
    "Q36": ([[71,72]], [], "The two source rows separately cover rivers and roads."),
    "Q40": ([[79]], [], "The equation defines both variables."),
    "Q47": ([[89]], [], "The text explains the categorical raster encoding."),
    "Q54": ([[95],[96]], [], "Each excerpt specifies both binary labels."),
    "Q55": ([[95]], [], "The point-to-raster procedure and values appear together."),
    "Q72": ([[130,131,132]], [], "Checking a maximum requires the column header and all rows."),
}


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))


def index(data):
    rows = data["questions"]
    result = {q["id"]:q for q in rows}
    if len(rows)!=75 or set(result)!={f"Q{i:02}" for i in range(1,76)}:
        raise ValueError("Expected Q01-Q75 exactly once")
    return result


def coverage(question, retrieved):
    hits = set(retrieved[:5])
    groups = [set(g) for g in question["evidence_sets"]]
    if any(g <= hits for g in groups):
        return "complete"
    if any(g & hits for g in groups) or hits.intersection(question["supporting_chunks"]):
        return "partial"
    return "missing"


def build():
    base, refs = read("dataset_expanded.json"), read("ground_truth_answers.json")
    if base["document"] != refs["document"] or base["document"].lower() != "sample.pdf":
        raise ValueError("Expected matching Sample.pdf inputs")
    source, answers = index(base), index(refs)
    result = []
    for key in sorted(source):
        raw, ref = source[key], answers[key]
        if raw["question"] != ref["question"] or sorted(raw["relevant_chunks"]) != sorted(ref["relevant_chunks"]):
            raise ValueError(f"{key} input mismatch")
        q = dict(ref)
        q["legacy_relevant_chunks"] = q.pop("relevant_chunks")
        groups, supporting, note = RULES.get(key, (
            ref["evidence_sets"], ref.get("supporting_chunks",[]),
            "Inherited from the reference-answer file. Pending independent review."))
        if not groups or any(not g or len(g)!=len(set(g)) for g in groups):
            raise ValueError(f"{key} invalid evidence groups")
        ids = set().union(*groups)
        if ids.intersection(supporting) or any(type(i) is not int or not 0<=i<147
                for i in ids.union(supporting,q["legacy_relevant_chunks"])):
            raise ValueError(f"{key} invalid chunk references")
        q.update(evidence_sets=groups, supporting_chunks=supporting,
                 annotation_rationale=note, reviewed_rule=key in RULES)
        if key=="Q20":
            q.update(question="According to the SHAP summary plot analysis in Section 6.1.7, which factors were most influential for XGBoost?",
                     reference_answer="Slope, TRI and distance to roads were most influential for XGBoost.",
                     key_points=["Slope","Terrain or topographic ruggedness index (TRI)","Distance to roads"],
                     grading_note="Require the three factors from Section 6.1.7. Do not merge in the conclusion's ranking.")
        if key=="Q33":
            q.update(reference_answer="Steep hilly terrain and intense monsoon rainfall increase landslide susceptibility.",
                     key_points=["Steep or hilly terrain","Intense monsoon rainfall"])
        if not q.get("reference_answer") or not q.get("key_points"):
            raise ValueError(f"{key} missing reference material")
        result.append(q)
    return dict(document=base["document"],version=2,status="draft_for_review",
                source_files=["dataset_expanded.json","ground_truth_answers.json"],
                scoring="Complete if any evidence set is contained in the top five. Partial if only some evidence or supporting chunks appear. Otherwise missing.",
                rerun_groups=["Q20"],archived_conflict_case=answers["Q20"],questions=result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",help="Validate without writing")
    args = parser.parse_args()
    data = build()
    q = index(data)
    tests = [("Q34",[89],"complete"),("Q36",[71],"partial"),
             ("Q72",[130,131],"partial"),("Q09",[133],"partial"),
             ("Q20",[138],"missing"),("Q20",[126],"complete")]
    for key, ids, expected in tests:
        if coverage(q[key],ids)!=expected:
            raise ValueError(f"Scoring check failed for {key}")
    print("Validated 75 questions, 16 reviewed rules and 6 scoring checks.")
    print("Refresh Q20 and rewrite its paraphrases before evaluating v2.")
    if args.check:
        return
    path = ROOT/"dataset_v2.json"
    text = json.dumps(data,indent=2,ensure_ascii=False)+"\n"
    if path.exists() and read(path.name)==data:
        print("Already up to date",path)
        return
    with path.open("x",encoding="utf-8") as f:
        f.write(text)
    print("Saved",path)


if __name__=="__main__":
    main()
