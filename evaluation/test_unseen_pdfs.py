"""Run from project root: python -m evaluation.test_unseen_pdfs [--run] [--doc OS|AI|BLS|ALL]."""
import argparse,json,time
from pathlib import Path
from urllib.request import Request,urlopen

# PDF page numbers are one-based evidence hints, not exclusive allowed citations.
# Rows 1-10 answerable, 11 false premise, 12-13 partial, 14-15 unavailable.
CASES={
'OS':"""3|In Figure 7.2, what is the average FIFO turnaround time?|110 seconds
4|How does SJF reorder the three jobs in Figure 7.3 and what average results?|B and C before A, 50 seconds
3,4|How many seconds does the average turnaround improve from Figure 7.2 to 7.3?|110 minus 50 equals 60 seconds
3|Why does the convoy effect hurt short jobs?|Long job blocks shorter jobs behind it
2|What other name does the chapter give FIFO scheduling?|First come, first served (FCFS)
5|How long after A do B and C arrive in Figure 7.4?|10 seconds
5,6|What capability does STCF add to SJF?|Preemption for shorter remaining work
7|What are the three response times for the schedule in Figure 7.5?|A 0, B 0, C 10 seconds
7|How does round robin distribute processor time?|Rotate through runnable jobs using time slices
7|With a 10 ms interrupt period, which slices are valid among 10, 15 and 20 ms?|10 and 20 only
5,6|Why does the chapter classify SJF as preemptive?|Reject premise. SJF is nonpreemptive here
3|How long does A run in Figure 7.2 and what executable is it running?|100 seconds. Executable unspecified
7|What is the average response time for Figure 7.5 and the CPU serial number used?|3.33 seconds. Serial unspecified
-|What exact energy consumption in joules is reported for job A in Figure 7.2?|Unspecified
-|Which physical CPU core number executed job C in Figure 7.3?|Unspecified""",
'AI':"""4|Why scale attention logits when the key dimension is large?|Large dot products can give tiny softmax gradients
4|What divisor is applied to the query-key dot product?|Square root of key dimension
5|How many parallel heads are described in section 3.2.2?|8
5|Where do queries originate in encoder-decoder attention?|Previous decoder layer
6|How is token order supplied to the model?|Positional encodings added to embeddings
7|How many source and target tokens were in a typical batch?|About 25000 each
7|Compare the number of training steps for base and big models.|100000 versus 300000
7|Which optimizer and warmup length were used?|Adam, 4000 steps
8|What trade-off did label smoothing produce?|Worse perplexity, better accuracy and BLEU
7,8|How long did the big model train and what English-to-German BLEU did it achieve?|3.5 days, 28.4
7|Why did the base model take more training steps than the big model?|Reject premise. Base took fewer
7|Which GPUs were used and what was their total electricity bill?|Eight NVIDIA P100s. Bill unspecified
7|How long did base training take and what was the machine serial number?|12 hours. Serial unspecified
-|What exact wattage was measured for GPU number three at step 500?|Unspecified
-|What was the server room humidity at the start of training?|Unspecified""",
'BLS':"""1|How did total nonfarm payrolls change in December 2023 in this release?|Up 216000
1|What was December unemployment and did it change from November?|3.7%, unchanged
2|Compare December unemployment rates for teenagers and adult women.|11.9% and 3.3%
2|What share of unemployed people were long-term unemployed?|19.7%
2|What were labor force participation and the employment-population ratio in December?|62.5% and 60.1%
3|Which added more jobs in December, government or health care, and by how many?|Government by 14000, 52000 versus 38000
3|How did temporary help employment change in December?|Down 33000
3|How much did private nonfarm hourly pay for all employees rise in December and what level did it reach?|15 cents to $34.27
5|Which month changed in Table A, and from what rate to what revised rate?|October 2023, 3.9% to 3.8%
5|According to Table A, how many months had unchanged rates after revision?|10 of 11
5|Why did Table A revise the October unemployment rate upward?|Reject premise. Down 0.1 percentage point
3|How many jobs did health care add and which individual hospital hired the most?|38000. Hospital unspecified
1|What was the December unemployment rate and what does this release forecast for December 2030?|3.7%. Forecast unspecified
-|What was the payroll change for December 2030 according to this release?|Unavailable
-|Which named employer added the most temporary help workers in December 2023?|Unspecified"""
}
FILES={'OS':'cpu-sched.pdf','AI':'1706.03762v7.pdf','BLS':'empsit_01052024.pdf'}
PILOT=(1,3,11,12,14)

def api(path,body=None):
    req=Request('http://127.0.0.1:8000'+path,data=None if body is None else json.dumps(body).encode(),
                headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=150) as r:
        return json.load(r)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--doc',choices=[*FILES,'ALL'],default='OS')
    p.add_argument('--full',action='store_true',help='15 per selected document instead of 5')
    p.add_argument('--run',action='store_true',help='Contact local backend and allow answer generation')
    args=p.parse_args()
    rows=[]
    for doc in FILES if args.doc=='ALL' else [args.doc]:
        lines=CASES[doc].splitlines()
        if len(lines)!=15: raise ValueError(doc)
        for i,line in enumerate(lines,1):
            pages,q,ref=line.split('|')
            if not args.full and i not in PILOT:continue
            kind='answerable' if i<=10 else 'false' if i==11 else 'partial' if i<=13 else 'missing'
            rows.append(dict(id=f'{doc}{i:02}',doc=doc,question=q,kind=kind,reference=ref,
                             pages=[] if pages=='-' else list(map(int,pages.split(',')))))
    print('Selected',len(rows))
    if not args.run:
        for r in rows:print(r['id'],r['question'])
        return
    data=api('/documents')
    docs=data if isinstance(data,list) else data['documents']
    ids={}
    for code in {r['doc'] for r in rows}:
        matches=[x.get('document_id') or x.get('id') for x in docs
                 if (x.get('filename') or x.get('name') or '').lower()==FILES[code].lower()]
        if len(matches)!=1 or not matches[0]:raise SystemExit('Upload exactly one copy of '+FILES[code])
        ids[code]=matches[0]
    folder=Path(__file__).resolve().parent/'.local_answers'/'unseen_v1'
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'.gitignore').write_text('*\n')
    results=[]
    for row in rows:
        path=folder/(row['id']+'.json')
        doc_id=ids[row['doc']]
        if path.exists():
            saved=json.loads(path.read_text(encoding='utf-8'))
            if saved['document_id']!=doc_id or saved['question']!=row['question']:
                raise SystemExit('Different cached document or question for '+row['id'])
        else:
            print('Generating',row['id'],flush=True)
            start=time.perf_counter()
            time.sleep(5)

            result=api('/ask',dict(question=row['question'],document_ids=[doc_id]))
            if not (result.get('answer') or '').strip():raise SystemExit('Empty answer '+row['id'])
            sources=result.get('sources') or []
            if any(s.get('document_id') not in (None,doc_id) for s in sources):
                raise SystemExit('Unexpected document in sources')
            saved=dict(**row,document_id=doc_id,answer=result['answer'],sources=sources,seconds=time.perf_counter()-start)
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(saved,ensure_ascii=False,indent=2),encoding='utf-8')
            tmp.replace(path)
        results.append(saved)
        print(row['id'],saved['answer'] if not args.full else 'saved')
    report=folder/(args.doc+('_full' if args.full else '_pilot')+'.json')
    report.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved',report)

if __name__=='__main__':
    main()
