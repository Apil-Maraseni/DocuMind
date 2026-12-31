"""Run from DocuMind root with python -m evaluation.refresh_answer_grades."""
import json
import os
import subprocess
import sys
from pathlib import Path
from evaluation.evaluate_answer_quality import DEFAULT, GRADES, LOCAL, ROOT, read, index, validate, fingerprint

BACKUP = LOCAL / "before_figure_5_1"
NEW = 'According to Figure 5.1, hyperparameter tuning is performed during the "Performing Hyperparameters Tuning" stage (Source 1, pp. 47–48).'


def require(test, message):
    if not test:
        raise SystemExit(message)


def keep(path):
    target = BACKUP / path.name
    if not target.exists():
        with target.open("xb") as f:
            f.write(path.read_bytes())
    return target


def update(old, current, sheet, dataset):
    grades = index(sheet["grades"])
    validate(old,grades)
    for key, row in current.items():
        ref = dataset[key]
        for field in ("question","reference_answer","key_points","grading_note","evidence_sets","supporting_chunks"):
            require(row.get(field)==ref.get(field), f"{key} stale {field}")
        if key not in ("Q62","Q63"):
            require(fingerprint(row)==fingerprint(old[key]), f"{key} changed. Review before reuse.")
    for field in ("question","answer","sources","top5"):
        require(current["Q62"][field]==old["Q62"][field],f"Q62 changed {field}")
    r = current["Q63"]
    require(r["answer"].strip()==NEW and r["top5"]==[119,112,27,124,96],
            "Q63 differs from the inspected result. Review manually.")
    require(r["question"]=="According to Figure 5.1, during which stage is hyperparameter tuning performed?",
            "Unexpected Q63 question")
    notes = {
        "Q62":"Covers the four stages but incorrectly adds Landslide Class Distribution, a preceding heading.",
        "Q63":"Identifies the activity but calls it a stage. Figure 5.1 groups it under Tuning Model Parameters. The flattened excerpt does not establish this hierarchy."
    }
    for key, note in notes.items():
        g = grades[key]
        require(not g["human_reviewed"],f"{key} already human-reviewed. Stopping.")
        g.update(sha256=fingerprint(current[key]),correctness=0.5,
                 completeness=1 if key=="Q62" else 0.5,faithfulness=0.5,
                 citation_correctness=0.5,unsupported_claim=True,unnecessary_refusal=False,
                 human_reviewed=False,reason=note)
    sheet["revision"]="figure-5.1"
    validate(current,grades)
    return sheet


def main():
    dataset = index(read(ROOT/"dataset_v2.json")["questions"])
    require(dataset["Q63"].get("requires_layout_review"),"Apply the figure correction first.")
    BACKUP.mkdir(parents=True,exist_ok=True)
    old = index(read(keep(DEFAULT))["details"])
    original_grades = keep(GRADES)
    validate(old,index(read(original_grades)["grades"]))
    previous = LOCAL/"answer_quality_v2_provisional.json"
    if previous.exists():
        keep(previous)
    print("Backup:",BACKUP,flush=True)
    if read(GRADES).get("revision")=="figure-5.1":
        validate(index(read(DEFAULT)["details"]),index(read(GRADES)["grades"]))
        print("Already updated.")
        return
    require(read(GRADES)==read(original_grades),"Grades changed after backup. Stopping.")
    staged = GRADES.with_suffix(".json.tmp")
    require(not staged.exists(),"Temporary grade file already exists.")
    prior = DEFAULT.read_bytes()
    try:
        subprocess.run([sys.executable,"-m","evaluation.generate_final_answers","--run","--max-new","0"],
                       cwd=ROOT.parent,check=True)
        report = read(DEFAULT)
        current = index(report["details"])
        require(report["summary"]["cache_hits"]==75 and report["summary"]["new"]==0,
                "Expected a full cache hit. Check for missing entries.")
        sheet = update(old,current,read(original_grades),dataset)
        staged.write_text(json.dumps(sheet,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        os.replace(staged,GRADES)
    except BaseException:
        DEFAULT.write_bytes(prior)
        staged.unlink(missing_ok=True)
        raise
    print("Updated Q62 and Q63. Other 73 fingerprints verified.")
    subprocess.run([sys.executable,"-m","evaluation.evaluate_answer_quality"],cwd=ROOT.parent,check=True)


if __name__=="__main__":
    main()
