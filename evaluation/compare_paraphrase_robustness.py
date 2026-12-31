"""Run from DocuMind root. Only load trusted local document pickles."""
import argparse
import json
import pickle
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def evaluate(query, doc, model, ranker, b, gold):
    pool = b.retrieve_candidates(query, [doc], model)
    enriched = b.enrich_candidates(pool, b.context_indexes)
    enriched = b.enrich_table_candidates(enriched, b.table_indexes)
    ranked = b.rerank_candidates(query, enriched, ranker)
    final = b.expand_table_evidence(
        ranked_candidates=ranked, selected_documents=[doc],
        table_indexes=b.table_indexes, context_indexes=b.context_indexes,
        final_k=5)
    ids = lambda rows: [int(x['chunk_index']) for x in rows]
    candidates, ranking, results = map(ids, (pool, ranked, final))
    def ranks(seq):
        return {str(i): seq.index(i)+1 if i in seq else None for i in sorted(gold)}
    return dict(top5=results, candidate_ranks=ranks(candidates),
                rerank_ranks=ranks(ranking), final_ranks=ranks(results),
                candidate_recall=len(gold.intersection(candidates))/len(gold),
                recall5=len(gold.intersection(results))/len(gold),
                rr10=next((1/r for r,i in enumerate(ranking[:10],1) if i in gold),0),
                missed_before_rerank=sorted(gold-set(results)-set(candidates)),
                missed_after_rerank=sorted((gold & set(candidates))-set(ranking[:5])-set(results)),
                displaced_by_expansion=sorted((gold & set(ranking[:5]))-set(results)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--only', help='Original ID, e.g. Q36')
    parser.add_argument('--document-id')
    args = parser.parse_args()
    def read(name):
        return json.loads((ROOT/name).read_text(encoding='utf-8-sig'))
    data = read('paraphrase_dataset.json')
    ref = read('dataset_expanded.json')
    original = {q['id']:q for q in ref['questions']}
    groups = data['questions']
    if data['document'] != ref['document'] or len({q['id'] for q in groups}) != 15 or len(groups)!=15:
        raise ValueError('Check document and group IDs')
    seen = set()
    for q in groups:
        source = original[q['id']]
        if any(q[k]!=source[k] for k in ('question','relevant_chunks')) or not q['relevant_chunks']:
            raise ValueError(q['id'])
        if len(q['paraphrases'])!=3:
            raise ValueError(q['id'])
        for text in [q['question'],*q['paraphrases']]:
            key = ' '.join(text.lower().split())
            if not key or key in seen:
                raise ValueError(text)
            seen.add(key)
    print('Validated 15 originals and 45 paraphrases against original IDs and labels.')
    if args.only:
        groups = [q for q in groups if q['id']==args.only.upper()]
        if not groups:
            parser.error('Unknown question ID')
    if not args.run:
        return
    from backend import main as b
    if (b.CANDIDATE_K,b.FINAL_K)!=(40,5) or not (b.ENABLE_CONTEXT_ENRICHMENT and b.ENABLE_TABLE_ENRICHMENT):
        raise ValueError('Expected depth 40, top 5, context and table enrichment enabled')
    docs = []
    for path in b.DOCUMENTS_DIR.glob('*.pkl'):
        with path.open('rb') as f:
            d = pickle.load(f)
        if (isinstance(d,dict) and d.get('filename','').lower()==data['document'].lower()
                and len(d['chunks'])==147 and (not args.document_id or d['document_id']==args.document_id)):
            docs.append(d)
    if len(docs)!=1:
        raise SystemExit('Expected one 147-chunk Sample.pdf. Select with --document-id from '+str([d['document_id'] for d in docs]))
    doc = docs[0]
    b.register_document(doc)
    model = b.load_embedding_model()
    ranker = b.CrossEncoder(b.RERANKER_NAME)
    rows = []
    for q in groups:
        for j,text in enumerate([q['question'],*q['paraphrases']]):
            r = evaluate(text,doc,model,ranker,b,set(q['relevant_chunks']))
            r.update(id=q['id'],variant=j,query=text)
            if j==0:
                base = r
            a,z = set(base['top5']),set(r['top5'])
            r['jaccard5'] = len(a&z)/len(a|z) if a|z else None
            r['delta_recall5'] = r['recall5']-base['recall5']
            rows.append(r)
            print(q['id'],j,r['top5'],'R@5',round(r['recall5'],3),flush=True)
            if args.only or r['recall5']<1:
                print('Candidate',r['candidate_ranks'],'Reranked',r['rerank_ranks'],'Final',r['final_ranks'])
    summary = {}
    for label,subset in [('original',[r for r in rows if not r['variant']]),
                         ('paraphrase',[r for r in rows if r['variant']])]:
        stats = {k:round(mean(r[k] for r in subset),4) for k in ('candidate_recall','recall5','rr10','delta_recall5')}
        if label=='paraphrase':
            values = [r['jaccard5'] for r in subset if r['jaccard5'] is not None]
            stats['mean_jaccard5']=round(mean(values),4) if values else None
            stats['recall_drops']=sum(r['delta_recall5']<0 for r in subset)
        summary[label]=stats
        print(label, stats)
    dest = ROOT/'.local_answers'/('paraphrase_'+(args.only or 'all').upper()+'.json')
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(dict(summary=summary,details=rows),indent=2),encoding='utf-8')
    print('Saved',dest)


if __name__ == '__main__':
    main()
