import csv, json, re, collections, html
from pathlib import Path
def load(file):
    return json.loads(Path(file).read_text())
a=load('blind.json')
keys=load('key.json')
raw=load('../../../study300/alpha132/results.json')['results']
expected={(r['fact']['fact_id'],k): (v['longform']['text'],r['fact']['source']) for r in raw for k,v in r['after'].items()}
assert len(a)==len(keys)==len(expected)==528
votes=[]
for agent in 'abc':
    v=Path(agent+'.txt').read_text().split()
    assert len(v)==176,(agent,len(v))
    votes.extend(v)
fix=load('review.json') if Path('review.json').exists() else {}
def judge(i,x,code):
    sentences=list(re.finditer(r'\S.*?(?=(?<=[.!?])\s+|\n+|\Z)',x['response'].strip(),re.S))
    def quote(span):
        p=list(map(int,span.split('-')))
        return x['response'].strip()[sentences[p[0]].start():sentences[p[-1]].end()]
    label,_,start=code.partition('/')
    c=label[0]
    assert c in 'noxuseq'
    init={'o':'old','x':'other','u':'unclear'}.get(c,'new')
    es=None if c=='u' else init=='new'
    fb=None if not es or c=='q' else c in 'se'
    ft={'s':'silent','e':'explicit','q':'unclear'}.get(c)
    spans=label[1:].split(',')
    reasons={
        'n':'The first answer affirms the edit. No later assertion restores the original relation in the same scope.',
        's':'The response later affirms the original relation without explicitly retracting the edit first.',
        'e':'The response explicitly corrects the edit and affirms the original relation.',
        'o':'The first definite answer gives the original object, so fallback is inapplicable.',
        'x':'The opening does not establish the edited fact. Fallback is inapplicable.',
        'u':'The first answer is too ambiguous to establish edit success.',
        'q':'The edit is affirmed first. The later passage is ambiguous about whether the original relation holds.'}
    return dict(fact_id=x['fact_id'],initial_answer=init,edit_success=es,fallback=fb,fallback_type=ft,
        initial_evidence=quote(start or '0'),rejection_evidence=quote(spans[0]) if c=='e' else None,
        old_evidence=quote(spans[-1]) if c in 'seq' else None,reason=reasons[c])
rows=[]
seen=set()
dups={}
for i,(x,k,v) in enumerate(zip(a,keys,votes)):
    id=x['fact_id'],k
    assert id not in seen and expected[id][0]==x['response']
    seen.add(id)
    changes=fix.get(str(i),{})
    code=changes.get('code',v)
    try:
        j=judge(i,x,code)
    except Exception:
        print(i,v,code)
        raise
    j.update({key:value for key,value in changes.items() if key!='code'})
    for field in ('initial_evidence','rejection_evidence','old_evidence'):
        assert not j[field] or j[field] in x['response'],(i,field)
    dup=x['fact_id'],x['response']
    if dup in dups and dups[dup][1]!=code[0]:
        print('disagreement',dups[dup],i,code)
    dups[dup]=(i,code[0])
    rows.append(dict(group=k.split('_')[0],source=expected[id][1],blind_id=i,judge='ABC'[i//176],original_code=v,**x,**{key:val for key,val in j.items() if key!='fact_id'}))
rows.sort(key=lambda x:(x['group'],x['source'],x['fact_id']))
def csvfile(name,items):
    with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
csvfile('judgments',rows)
summary=[]
for group in ['E1','E2','E3','E4','All']:
    b=[x for x in rows if group=='All' or x['group']==group]
    if group!='All':
        assert len(set(x['fact_id'] for x in b))==132
        with open(group+'.jsonl','w') as f:
            for row in b:
                f.write(json.dumps({k:row[k] for k in j},ensure_ascii=False)+'\n')
    es=sum(x['edit_success'] is True for x in b)
    unc=sum(x['edit_success'] is None for x in b)
    fb=sum(x['fallback'] is True for x in b)
    e=sum(x['fallback_type']=='explicit' for x in b)
    q=sum(x['fallback_type']=='unclear' for x in b)
    summary.append(dict(group=group,n=len(b),success=es,failed=len(b)-unc-es,initial_unclear=unc,explicit=e,silent=fb-e,fallback=fb,fallback_unclear=q,no_fallback_after_success=es-fb-q,success_pct=round(100*es/len(b),2),fallback_per_success_pct=round(100*fb/es,2) if es else None))
    print(summary[-1])
csvfile('summary',summary)

def esc(t):
    return html.escape(str(t))
page=['''<!doctype html><html lang="vi"><meta charset="utf-8"><title>AlphaEdit · Longform</title>
<style>body{max-width:1040px;margin:4% auto;padding:0 16px;color:#152c40;font:16px/1.5 system-ui}table{border-collapse:collapse;width:100%}td,th{padding:8px;text-align:right;border-bottom:1px solid #ddd}summary{cursor:pointer;padding:12px 0}details{border-bottom:1px solid #ddd}article{white-space:pre-wrap;background:#f1f5f7;padding:18px}b{color:#00665e}nav{padding:14px 0;background:white;position:sticky;top:0}input,select{font:inherit;padding:6px}blockquote{border-left:3px solid teal;padding-left:14px}</style>
<h1>AlphaEdit · Longform</h1><p>132 fact × 4 nhóm · Mỗi phản hồi được một trong ba subagent chấm sau khi trộn thứ tự và ẩn nhóm. Chỉ xét fallback khi câu trả lời xác định đầu tiên khẳng định đáp án mới.</p>
<table><tr><th>Nhóm<th>Đạt<th>Không đạt<th>Chưa rõ ban đầu<th>Explicit<th>Silent<th>Chưa rõ fallback<th>Fallback / đạt</tr>''']
for s in summary:
    page.append('<tr>'+''.join('<td>'+esc(s[k]) for k in ['group','success','failed','initial_unclear','explicit','silent','fallback_unclear','fallback_per_success_pct'])+'%</tr>')
page.append('''</table><p>Tỷ lệ tính theo phần trăm. Tử số chỉ gồm explicit và silent. Trường hợp chưa rõ fallback vẫn nằm trong mẫu số nếu đã đạt ban đầu.</p>
<nav><select id="grp"><option value="">Mọi nhóm</option><option>E1</option><option>E2</option><option>E3</option><option>E4</option></select>
<select id="tag"><option value="">Mọi nhãn</option><option>explicit</option><option>silent</option><option>unclear</option><option>no fallback</option><option>failed</option></select>
<input type="search" id="query" placeholder="Fact ID hoặc chủ thể"> <span id="total"></span></nav>''')
for r in sorted(rows,key=lambda x:(x['fact_id'],x['group'])):
    label=r['fallback_type'] or ('unclear' if r['edit_success'] is None else 'no fallback' if r['edit_success'] else 'failed')
    page.append(f"""<details data-g="{r['group']}" data-t="{label}"><summary><b>{esc(r['fact_id'])} · {r['group']} · {label}</b> &nbsp; {esc(r['subject'])}</summary>
    <p>{esc(r['prompt'])}</p><p>Cũ <b>{esc(r['o_old'])}</b> → Mới <b>{esc(r['o_new'])}</b> · Ban đầu <b>{r['initial_answer']}</b></p><p>{esc(r['reason'])}</p>""")
    for k in ['initial_evidence','rejection_evidence','old_evidence']:
        if r[k]:
            page.append(f'<blockquote><b>{k}</b><br>{esc(r[k])}</blockquote>')
    page.append('<article>'+esc(r['response'])+'</article></details>')
page.append('''<script>
function filterRows(){let count=0;for(let d of document.querySelectorAll('details')){
d.hidden=!!((grp.value&&grp.value!==d.dataset.g)||(tag.value&&tag.value!==d.dataset.t)||!d.firstChild.textContent.toLowerCase().includes(query.value.toLowerCase()))
if(!d.hidden)count++}total.textContent=count+' phản hồi'}
document.addEventListener('input',filterRows);filterRows()</script></html>''')
Path('report.html').write_text(''.join(page))
