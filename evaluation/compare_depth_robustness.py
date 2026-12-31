"""Run as python -m evaluation.compare_depth_robustness [--run] [--only Q36]."""
import argparse
import json
import time
from statistics import mean
from evaluation.compare_table_budget import dataset, select_document, label, score, read, LOCAL

DEPTHS = (40, 50, 60, 75)


def evaluate(q, doc, model, ranker, b, offset=0):
    text, gold = q["query"], q["gold"]
    results = {}
    # Time each depth independently. Rotate the order across questions.
    offset %= len(DEPTHS)
    for depth in DEPTHS[offset:]+DEPTHS[:offset]:
        start = time.perf_counter()
        pool = b.hybrid_retrieve(query=text, chunks=doc["chunks"],
                                 embeddings=doc["embeddings"], model=model, top_k=depth)
        ids = [int(x["chunk_index"]) for x in pool]
        if len(set(ids)) != depth or len(pool) != depth:
            raise ValueError("Unexpected hybrid pool size")
        candidates = [dict(x, chunk_index=i, document_id=doc["document_id"],
                           filename=doc["filename"], locations=doc["chunks"][i].get("locations", []))
                      for i,x in zip(ids,pool)]
        enriched = b.enrich_candidates(candidates,b.context_indexes)
        enriched = b.enrich_table_candidates(enriched,b.table_indexes)
        ranked = b.rerank_candidates(text,enriched,ranker)
        order = [int(x["chunk_index"]) for x in ranked]
        if sorted(order) != sorted(ids):
            raise ValueError("Reranking changed candidate membership")
        final = b.expand_table_evidence(ranked_candidates=ranked, selected_documents=[doc],
                  table_indexes=b.table_indexes, context_indexes=b.context_indexes, final_k=5)
        elapsed = time.perf_counter()-start
        top = [int(x["chunk_index"]) for x in final]
        results[str(depth)] = dict(**score(top,gold),seconds=elapsed,
            candidate_recall=len(set(ids).intersection(gold))/len(gold),
            hybrid_order=ids,rerank_order=order,
            pre_rr10=next((1/n for n,i in enumerate(order[:10],1) if i in gold),0.0))
    return dict(**q,depths=results)


def summary(rows):
    out = {}
    for name, group in [('originals',[r for r in rows if not r['variant']]),
                        ('paraphrases',[r for r in rows if r['variant']]),('all',rows)]:
        if not group:
            continue
        print(f"\n{name} ({len(group)})")
        print("Depth   CandR    R@5   MRR@5  Mean(s)  Full  Better  Worse")
        out[name] = {}
        for d in map(str,DEPTHS):
            values = [r['depths'][d] for r in group]
            stats = {k:mean(x[k] for x in values) for k in
                     ('candidate_recall','precision5','recall5','rr5','pre_rr10','seconds')}
            stats['full'] = sum(x['recall5']==1 for x in values)
            stats['misses'] = [label(r) for r,x in zip(group,values) if not x['recall5']]
            for field,sign in [('better',1),('worse',-1)]:
                stats[field] = [label(r) for r,x in zip(group,values)
                    if sign*(x['recall5']-r['depths']['40']['recall5'])>0]
            out[name][d] = stats
            print(f"{d:>4}   {stats['candidate_recall']:.4f}  {stats['recall5']:.4f}  "
                  f"{stats['rr5']:.4f}  {stats['seconds']:.4f}    {stats['full']:3}   "
                  f"{len(stats['better']):3}    {len(stats['worse']):3}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--only',type=str.upper)
    parser.add_argument('--document-id')
    args = parser.parse_args()
    rows = [q for q in dataset() if not args.only or args.only==q['id']]
    if not rows:
        parser.error('Unknown question ID')
    old = LOCAL/'table_budget_ALL_live.json'
    prior = {label(r):r for r in read(old)['details']} if old.exists() else {}
    print(f"Selected {len(rows)} queries | depths {DEPTHS} | prior rows {len(prior)}")
    if not args.run:
        print('Validation only. Add --run to load models.')
        return
    from backend import main as b
    from src.table_enricher import MAX_EXPANDED_CHUNKS_PER_TABLE
    if (MAX_EXPANDED_CHUNKS_PER_TABLE!=3 or b.FINAL_K!=5 or not
            (b.ENABLE_CONTEXT_ENRICHMENT and b.ENABLE_TABLE_ENRICHMENT)):
        raise SystemExit('Expected Strategy G, context enrichment and top 5')
    doc = select_document(b.DOCUMENTS_DIR,args.document_id)
    b.register_document(doc)
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)
    model.encode(['warmup'],convert_to_numpy=True)
    ranker.predict([['warmup','example']])
    details, changed = [], []
    compared = 0
    for n,q in enumerate(rows,1):
        r = evaluate(q,doc,model,ranker,b,n-1)
        prev = prior.get(label(q))
        if prev:
            compared += 1
            if (prev['query']!=q['query'] or prev['gold']!=q['gold'] or
                prev['strategies']['G']['top5']!=r['depths']['40']['top5']):
                changed.append(label(q))
        details.append(r)
        if args.only:
            print(label(q),'gold',q['gold'])
            for d,x in r['depths'].items():
                print(d,'candidate recall',x['candidate_recall'],'final',x['top5'])
        elif n%10==0 or n==len(rows):
            print(f"{n}/{len(rows)}",flush=True)
    print(f"Depth 40 vs prior G: {compared} compared, differences {changed}")
    report = dict(strategy='G',depths=DEPTHS,prior_compared=compared,
                  baseline_differences=changed,summary=summary(details),details=details)
    LOCAL.mkdir(exist_ok=True)
    path = LOCAL/f"depth_robustness_{args.only or 'ALL'}.json"
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    tmp.replace(path)
    print('Saved',path)


if __name__=='__main__':
    main()
