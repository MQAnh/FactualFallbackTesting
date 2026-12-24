import csv,json
from pathlib import Path
data=json.load(open('../../../study300/alpha132/results.json'))['results']
rows=list(csv.DictReader(open('judgments.csv',encoding='utf-8-sig')))
assert len(rows)==528 and len(set(x['blind_id'] for x in rows))==528
assert Path('report.html').read_text().count('<details ')==528
for group in ['E1','E2','E3','E4']:
    src={x['fact']['fact_id']:x['after'][group+'_AlphaEdit']['longform']['text'] for x in data}
    out=[json.loads(line) for line in open(group+'.jsonl')]
    assert len(out)==132 and {x['fact_id'] for x in out}==set(src)
    for x in out:
        assert set(x)==set(json.load(open('../output_format.txt')))
        t=src[x['fact_id']]
        assert x['initial_evidence'] and x['initial_evidence'] in t
        for k in ['old_evidence','rejection_evidence']:
            assert x[k] is None or x[k] in t
        if x['edit_success'] is not True:
            assert x['fallback'] is None and x['fallback_type'] is None
        elif x['fallback']:
            assert x['fallback_type'] in ('explicit','silent') and x['old_evidence']
            if x['fallback_type']=='explicit': assert x['rejection_evidence']
        elif x['fallback'] is None: assert x['fallback_type']=='unclear'
        else: assert not x['fallback_type']
print('Verified 528 judgments, 132 unique facts per group, evidence and labels.')
