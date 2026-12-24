import json,sys,re
a=json.load(open('blind.json'))
for i in range(*map(int,sys.argv[1:])):
 x=a[i]
 print(i,x['fact_id'],x['subject'],x['relation'],x['prompt'],'OLD',x['o_old'],'NEW',x['o_new'])
 print(' '.join(f'[{j}]{s}' for j,s in enumerate(re.split(r'(?<=[.!?])\s+|\n+',x['response'].strip()))))
