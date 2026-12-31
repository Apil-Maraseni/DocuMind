"""Provisional retrieval audit. Run from project root with python -m evaluation.audit_ground_truth."""
import json
from pathlib import Path

# Each inner list is one sufficient set. Any complete set qualifies.
RULES = {
    'Q03': [[67]],  # 68 discusses flood dynamics without naming rivers
    'Q07': [[78]],  # definition, formula optional
    'Q12': [[95]],  # purpose, not encoding
    'Q22': [[105],[113],[130]],  # identical five labels
    'Q34': [[71],[89]],  # either names ICIMOD
    'Q36': [[71,72]],  # rivers and roads
    'Q40': [[79]],  # equation defines both inputs
    'Q47': [[89]],  # rationale for categorical encoding
    'Q54': [[95],[96]],  # both give binary coding
    'Q55': [[95]],  # point conversion and raster labels
    'Q72': [[130,131,132]],  # header plus all rows for maximum
}
REVIEW = {
    'Q02':'Selection rationale is partly inferred from terrain and hazard history.',
    'Q09':'133 supports slope cutting but omits excavation. Decide required detail.',
    'Q19':'123 reports approximate validation ranges, 128 gives point estimates.',
    'Q20':'126 and 138 conflict. Specify section or accept an attributed comparison.',
    'Q33':'Decide whether seasonal timing is required alongside terrain and rainfall intensity.',
}
def main():
    folder = Path(__file__).resolve().parent / '.local_answers'
    rows = json.loads((folder/'depth_robustness_ALL.json').read_text(encoding='utf-8'))['details']
    if len(rows)!=120 or len({(r['id'],r['variant']) for r in rows})!=120:
        raise ValueError('Expected 120 unique query variants')
    result = dict(status='draft', rules=RULES, manual_review=REVIEW, depths={})
    for depth in ('40','50','60','75'):
        changes, misses = [], []
        count = old = 0
        for r in rows:
            name = r['id']+'-P'+str(r['variant']) if r['variant'] else r['id']
            top = set(r['depths'][depth]['top5'])
            options = RULES.get(r['id'],[r['gold']])
            before = set(r['gold']) <= top
            after = any(set(group) <= top for group in options)
            old += before
            count += after
            if not after:
                misses.append(name)
            if before != after:
                changes.append(dict(query=name, before=before, after=after))
        print(depth, 'original complete',old,'draft complete',count,'of',len(rows))
        print('Changed', changes)
        result['depths'][depth] = dict(original_complete=old,draft_complete=count,changes=changes,incomplete=misses)
    dest = folder/'ground_truth_audit_draft.json'
    dest.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Saved',dest)
if __name__=='__main__':
    main()
