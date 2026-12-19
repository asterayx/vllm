from pathlib import Path
import json,sys,statistics as st,math,re,collections
d=Path(__file__).resolve().parent
b=d.parents[1];j=json.loads
def stats(label):
 p=d/label
 data=[j(t)for t in (p/'results.jsonl').read_text().splitlines()]
 dic={t['case']:t for t in data}
 a=[x for x in data if x['case'].startswith('8x8')]
 if a:
  tt=sorted(s['tt'] for x in a for s in x['requests'])
  dic['8k']={'n':len(tt),'p95':tt[math.ceil(.95*len(tt))-1],'tt':st.median(tt),'out':st.median(x['out']for x in a),'max':max(tt),'dec':st.median(s['dec']for x in a for s in x['requests'])}
 m=collections.Counter()
 for t in data:m.update(t.get('metrics',{}))
 if m:
  dic['metrics']={'hits':m['prefix_cache_hits_total'],'preempt':m['num_preemptions_total'],'accept':round(100*m['spec_decode_num_accepted_tokens_total']/max(m['spec_decode_num_draft_tokens_total'],1),2)}
 cnt=collections.Counter();alg=collections.Counter();g=collections.Counter()
 for l in p.glob('comm.*'):
  for line in l.open(errors='ignore'):
   if ' via ' in line and 'Channel ' in line:cnt[line.split()[-1]]+=1
   if ' Bytes -> Algo ' in line:
    t=line.split('INFO ')[-1].split()
    if t[0]=='AllReduce:':alg[t[5]+'_'+t[7]]+=1
    if t[0]=='AllGather:':g[int(t[1])]+=1
 dic['nccl']={'channels':cnt,'ar':alg,'ag':g.most_common(12)}
 try:
  f=lambda label:j((b/'perf'/('com_'+label+'-benchmark.json')).read_text())['samples']
  ss=f(label)
  dic['match']={a:sum(x['output']==y['output'] for x,y in zip(f(a),ss))for a in ['original','p0']}
  dic['short_tps']=[round(x['decode_tps'],2) for x in ss]
 except (FileNotFoundError,KeyError): pass
 (p/'report.json').write_text(json.dumps(dic,indent=2))
 print(label,'short',round(dic['short']['dec'],2),'pass',dic.get('quality',{}).get('passed'),dic.get('short_tps'),dic.get('match'))
 print({k:tuple(round(x,3) for x in [v['tt'],v['dec'],v['out']]) for k,v in dic.items() if 'tt' in v},dic.get('metrics'))
 print('8k',dic.get('8k'),cnt,alg,g.most_common(5))
for label in sys.argv[1:]:stats(label)
