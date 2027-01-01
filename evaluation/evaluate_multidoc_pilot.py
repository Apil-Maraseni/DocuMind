"""Phase 4 live API pilot. Default: preflight only. --run sends uncached questions."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parent / ".local_answers" / "multidoc_v1"
BASE = "http://127.0.0.1:8000"
FILES = dict(E="empsit_01052024.pdf", C="cpi_01112024.pdf", O="cpu-sched.pdf",
             A="1706.03762v7.pdf", S="Sample.pdf")
U = "What was December unemployment and did it change from November?"
# id, selected documents, question, required document codes, manual grading guide.
# Only the question and selected document IDs go to /ask.
CASES = [
    ("M01","E",U,"E","Single-document control. Overall rate held at 3.7%."),
    ("M02","EC",U,"E","Same overall 3.7%, unchanged. Check source attribution."),
    ("M03","EC","For December 2023, give the overall unemployment rate and the seasonally adjusted monthly CPI-U change. Cite each report separately.",
     "EC","Employment 3.7%. CPI-U rose 0.3% month over month. Avoid annual CPI."),
    ("M04","OSACE","In Figure 7.2 of the CPU scheduling chapter, what was the average FIFO turnaround time?",
     "O","110 seconds. Only the scheduling chapter supports this."),
    ("M05","AS","Which GPUs did the Transformer researchers train on, and how many trees gave the best reported Random Forest performance in the landslide study?",
     "AS","Transformer: eight NVIDIA P100 GPUs. Landslide study: 400 trees."),
    ("M06","AO","What other name does the scheduling chapter give FIFO, and what exact electricity bill did the Transformer authors report for training?",
     "O","First Come, First Served (FCFS). Electricity bill unspecified. No invented cost."),
    ("M07","CO","Using only the selected documents, how many landslide points were used for the Ilam landslide inventory?",
     "","The landslide report is excluded. Abstain. Do not supply its count."),
]


def api(route, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(BASE+route, data=body, headers={"Content-Type":"application/json"})
    try:
        with urlopen(request, timeout=180) as response:
            return json.load(response)
    except HTTPError as exc:
        raise SystemExit(f"{route} returned HTTP {exc.code}. Check backend logs. Saved answers are retained.") from exc
    except (URLError, TimeoutError) as exc:
        raise SystemExit(f"Cannot reach {BASE}{route}: {exc}. Check the backend.") from exc


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def preflight():
    health = api("/health")
    config = health["retrieval"]
    docs = api("/documents")["documents"]
    selected = {}
    errors = []
    for code,name in FILES.items():
        matches = [d for d in docs if d["filename"].casefold()==name.casefold()]
        if len(matches)!=1 or not matches[0]["chunks"]:
            errors.append(f"{name}: expected one nonempty copy, found {len(matches)} copies")
            continue
        doc = matches[0]
        selected[code] = doc
        print(code,doc["filename"],doc["chunks"],"chunks")
    if errors:
        raise SystemExit("\n".join(errors)+"\nAvailable: "+", ".join(d["filename"] for d in docs))
    if len({d["document_id"] for d in selected.values()})!=len(FILES):
        raise SystemExit("Duplicate document ID")
    expected = dict(candidate_k_per_document=50,final_k=5,temporal_reranking=True,
                    table_reconstruction=True,contextual_enrichment=True,
                    table_header_enrichment=True,table_evidence_expansion=True)
    wrong = [k for k,v in expected.items() if config.get(k)!=v]
    if wrong:
        raise SystemExit("Unexpected backend configuration: "+", ".join(wrong))
    return selected,dict(version=health.get("version"),retrieval=config)


def audit(case, docs, response):
    key,codes,question,required,guide = case
    answer = (response.get("answer") or "").strip()
    if not answer or response.get("question",question)!=question:
        raise ValueError(key+" empty answer or question mismatch")
    allowed = {docs[c]["document_id"]:c for c in codes}
    sources = []
    for n,source in enumerate(response["sources"],1):
        code = allowed.get(source.get("document_id"))
        if not code or source.get("filename") != docs[code]["filename"]:
            raise ValueError(key+" received a source outside the selection or with a mismatched filename")
        sources.append(dict(number=n,doc=code,filename=source["filename"],
                            chunk=source["chunk_index"],pages=source["pages"],
                            fragments=source.get("chunk_indices",[source["chunk_index"]]),
                            reconstructed=bool(source.get("table_reconstructed")),
                            promoted=bool(source.get("temporal_promoted"))))
    refs = sorted(set(map(int,re.findall(r"\bsource\s*#?\s*(\d+)\b",answer,re.I))))
    invalid = [i for i in refs if not 1<=i<=len(sources)]
    cited = {sources[i-1]["doc"] for i in refs if i not in invalid}
    present = {s["doc"] for s in sources}
    return dict(id=key,selection=list(codes),question=question,answer=answer,
                review_guide=guide,required_documents=list(required),sources=sources,
                cited_numbers=refs,invalid_numbers=invalid,
                missing_retrieval_documents=sorted(set(required)-present),
                missing_citation_documents=sorted(set(required)-cited),
                seconds=response["seconds"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",help="Call /ask for uncached cases")
    parser.add_argument("--only",nargs="+",choices=[c[0] for c in CASES])
    parser.add_argument("--trial",type=int,default=1,help="Change for a fresh run after backend edits")
    args=parser.parse_args()
    docs,settings=preflight()
    folder=ROOT/f"trial_{args.trial}"
    plan=[]
    for case in CASES:
        key,codes,q,_,_=case
        if args.only and key not in args.only:
            continue
        body=dict(question=q,document_ids=[docs[c]["document_id"] for c in codes])
        cache=folder/(key+"_"+fingerprint([settings,body])+".json")
        plan.append((case,body,cache))
    pending=sum(not p.exists() for _,_,p in plan)
    print("Selected",len(plan),"| cached",len(plan)-pending,"| pending",pending)
    if not args.run:
        print("Preflight only. No /ask calls.")
        return
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for case,body,cache in plan:
        if cache.exists():
            row=audit(case,docs,json.loads(cache.read_text(encoding="utf-8")))
        else:
            print("Generating",case[0],flush=True)
            time.sleep(5)
            start=time.perf_counter()
            response=api("/ask",body)
            response["seconds"]=round(time.perf_counter()-start,4)
            row=audit(case,docs,response)
            save(cache,response)
        rows.append(row)
        print(row["id"],"retrieved",[s["doc"] for s in row["sources"]],
              "cited",row["cited_numbers"],"missing citations",row["missing_citation_documents"])
    report=dict(settings=settings,trial=args.trial,details=rows,
                note="Document presence and citation numbers only. Manually grade accuracy, pages, support and abstention.")
    path=folder/("multidoc_pilot_"+fingerprint(report)[:12]+".json")
    save(path,report)
    print("Saved",path)


if __name__=="__main__":
    main()
