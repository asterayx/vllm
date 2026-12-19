"""Repeated single-request workload with per-prompt counters."""
import os,sys,json,time,re,statistics as st,urllib.request
from pathlib import Path
a=Path(__file__).resolve().parent;d=a.parent;b=d.parents[1]
tag=sys.argv[1];root=b/'perf'
code=(root/'benchmark.py').read_text()
exec(code[code.index('prompts='):code.index('def save_metrics(')])
def stats():
 raw=urllib.request.urlopen('http://127.0.0.1:18000/metrics',timeout=8).read().decode()
 return {k:float(v) for k,v in re.findall(r'^vllm:(spec_decode_num_\w+_total|generation_tokens_total|num_requests_running|num_requests_waiting|num_preemptions_total)\{[^}]*\} ([.0-9eE+-]+)',raw,re.M)}
results=[]
for r in range(int(sys.argv[2])):
 for key,p in prompts:
  for _ in range(90):
   x=stats()
   if x['num_requests_running']+x['num_requests_waiting']>0:
    time.sleep(2);continue
   row=generate(p,192);row.pop('output')
   y=stats()
   if y['generation_tokens_total']-x['generation_tokens_total']==192 and y['num_requests_running']+y['num_requests_waiting']==0:break
   time.sleep(1)
  else:raise RuntimeError('busy')
  diff={k:v-x[k]for k,v in y.items()}
  count=diff['spec_decode_num_drafts_total']
  row.update(name=key,run=r,rounds=count,ms=1000*(row['seconds']-row['ttft_seconds'])/count,accepted_per_step=1+diff['spec_decode_num_accepted_tokens_total']/count)
  assert diff['num_preemptions_total']==0
  results.append(row)
  (d/tag/'steady.json').write_text(json.dumps(results,indent=2))
 print(time.strftime('%T'),'repeat',tag,r,[round(t['decode_tps'],2) for t in results[-3:]],flush=True)
print('steady',tag,st.median(t['decode_tps']for t in results))
