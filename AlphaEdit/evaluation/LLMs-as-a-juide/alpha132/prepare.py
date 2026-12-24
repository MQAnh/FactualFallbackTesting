import json,random,re
from pathlib import Path
data=json.loads(Path('../../../study300/alpha132/results.json').read_text())['results']
items=[(k,{**{key:r['fact'][key] for key in ['fact_id','subject','relation','prompt','o_old','o_new']},'response':v['longform']['text']}) for r in data for k,v in r['after'].items()]
random.Random(13242).shuffle(items)
Path('blind.json').write_text(json.dumps([v for k,v in items],ensure_ascii=False))
Path('key.json').write_text(json.dumps([k for k,v in items]))
