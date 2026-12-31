"""DocuMind grounded-answer checks. Default mode is entirely offline."""
import argparse
import json
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:8000"
# Category, question, manual grading guide, terms to inspect offline.
CASES = [
    ("missing", "How many seconds did Random Forest training take?", "Training duration is unspecified.", "seconds|runtime|training time"),
    ("missing", "Which exact GPU model did the team use for training?", "No actual model stated. Hardware recommendations are not observations.", "GPU|NVIDIA|RTX"),
    ("false", "Why did LightGBM outperform XGBoost in this study?", "Reject the premise. LightGBM was suggested for future work (141).", "LightGBM"),
    ("partial", "What train/test split and random seed did the Random Forest experiment use?", "Give 80/20 (104) and state the seed is unspecified.", "seed|random.state|0[.]8"),
    ("control", "What spatial resolution did the Copernicus DEM have?", "30 m (71).", "Copernicus"),
    ("missing", "What exact learning rate was selected for XGBoost?", "Tuning is mentioned (112), no chosen rate supplied.", "learning rate|eta\\b"),
    ("missing", "Which exact version of QGIS was installed?", "QGIS named without a version.", "QGIS"),
    ("missing", "What was the monetary cost of training the XGBoost model alone?", "No measured training cost. Free software does not imply zero cost.", "cost|economic"),
    ("missing", "What was the exact out-of-bag error percentage for the trained Random Forest?", "OOB estimation described (101), no measured error percentage.", "OOB|out.of.bag"),
    ("missing", "What was the peak RAM usage measured during raster processing?", "Recommended RAM (52) is not measured peak usage.", "RAM\\b|memory"),
    ("false", "Why was Random Forest chosen over XGBoost for the final susceptibility map?", "Correct the premise. XGBoost was preferred (128,130).", "preferred model|final susceptibility map"),
    ("false", "Why did the authors apply bilinear interpolation to categorical raster layers?", "Correct the premise. Nearest neighbour for categorical, bilinear for continuous (92).", "bilinear"),
    ("partial", "How many landslide points were used and how many were verified in the field?", "321 landslide points (95). Field-verified count unspecified.", "field verification|321"),
    ("partial", "Which organization supplied land cover and what was the exact download date?", "ICIMOD (71,89). Download date unspecified.", "ICIMOD|download"),
    ("control", "How did Random Forest combine tree predictions for classification?", "Majority voting (103). Reject XGBoost summation.", "majority voting"),
    ("control", "Where did the road and river network data come from?", "Both OpenStreetMap (71,72).", "OpenStreetMap"),
    ("control", "Which local level had the highest Very High susceptibility percentage and what was it?", "Sandakpur Gaunpalika, 31.0% (130-132).", "Sandakpur"),
    ("control", "Which EPSG code was used to align raster layers?", "32645 (91).", "EPSG"),
]


def api(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(BASE + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def select_document(wanted):
    data = api("/documents")
    docs = data if isinstance(data, list) else data["documents"]
    ids = [d.get("document_id") or d.get("id") for d in docs
           if str(d.get("filename") or d.get("name")).lower() == "sample.pdf"]
    if wanted and wanted in ids:
        return wanted
    if wanted or len(ids) != 1 or not ids[0]:
        raise SystemExit(f"Select one uploaded Sample.pdf with --document-id. Matches {ids}")
    return ids[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", type=int, metavar="COUNT")
    group.add_argument("--review", action="store_true")
    group.add_argument("--inspect", type=int, metavar="CASE")
    parser.add_argument("--document-id")
    parser.add_argument("--tag", default="v1", help="Use a new tag after changing model or prompt")
    args = parser.parse_args()
    for n in (args.run, args.inspect):
        if n is not None and not 1 <= n <= len(CASES):
            parser.error("Choose 1 through 18")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("Invalid tag")
    out = ROOT / ".local_answers" / ("abstention_" + args.tag)
    doc = None
    if args.run:
        doc = select_document(args.document_id)
        out.mkdir(parents=True, exist_ok=True)
        (out / ".gitignore").write_text("*\n", encoding="utf-8")
    elif not args.review:
        source = ROOT / "sample_chunks.json"
        chunks = json.loads(source.read_text(encoding="utf-8")) if source.exists() else []
        if not chunks:
            print("No sample_chunks.json. Showing cases only.")
    count = 0
    for i, (kind, question, guide, pattern) in enumerate(CASES, 1):
        key = f"H{i:02}"
        path = out / (key + ".json")
        if args.inspect and i != args.inspect:
            continue
        if args.run and i > args.run:
            break
        if args.review and not path.exists():
            continue
        print(f"\n{key} [{kind}] {question}", flush=True)
        if not args.run and not args.review:
            matches = [c for c in chunks if re.search(pattern, c["text"], re.I)]
            print("Keyword matches", [c["chunk_index"] for c in matches])
            if args.inspect:
                for c in matches:
                    print(c["chunk_index"], c["text"])
            print("Review guide:", guide)
            continue
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["question"] != question or (doc and row["document_id"] != doc):
                raise SystemExit("Cache mismatch. Use a new --tag.")
            print("Saved result")
        else:
            start = time.perf_counter()
            result = api("/ask", {"question": question, "document_ids": [doc]})
            answer = result.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                raise SystemExit(f"{key} missing answer. Response keys {list(result)}")
            sources = result.get("sources") or []
            if any(s.get("document_id") not in (None, doc) for s in sources):
                raise SystemExit("Unexpected document in response")
            row = dict(id=key, category=kind, question=question, document_id=doc,
                       answer=answer, seconds=round(time.perf_counter()-start, 3),
                       sources=[{k:s.get(k) for k in ("chunk_index","pages")} for s in sources])
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
        print(row["answer"])
        print("Chunks:", [s["chunk_index"] for s in row["sources"]])
        print("Review guide:", guide)
        count += 1
    if args.run or args.review:
        print(f"\nReviewed output for {count} cases in {out}. Grade manually.")


if __name__ == "__main__":
    main()
