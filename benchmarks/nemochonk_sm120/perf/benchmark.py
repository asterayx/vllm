import json,time,urllib.request,statistics,re,sys
from pathlib import Path
root=Path('/home/roccen/nemochonk-deploy/perf');label=sys.argv[1]
prompts=[('code','Write a complete Python implementation of a thread-safe LRU cache with type hints, detailed comments, usage examples, and unit tests. Explain every important design decision.'),('chinese','请详细解释 TCP 三次握手和四次挥手的每个步骤、状态变化、重传机制，以及 TIME_WAIT 存在的原因。逐项展开，至少一千字。'),('sequence','List the integers from 1 to 500, one per line, without skipping any number. Output only the list.')]
def load():
 try:
  text=urllib.request.urlopen('http://127.0.0.1:18000/metrics',timeout=4).read().decode()
  out={}
  for key in ['num_requests_running','num_requests_waiting']:
   vals=re.findall(r'^vllm:'+key+r'\{[^}]*\} ([0-9.eE+-]+)$',text,re.M);out[key]=sum(map(float,vals))
  return out
 except Exception:return {}
def generate(prompt,n):
 body={'model':'nemochonk-flash-422b-a24b-preview','messages':[{'role':'user','content':prompt}],'max_tokens':n,'min_tokens':n,'ignore_eos':True,'temperature':0,'seed':42,'reasoning_effort':'low','stream':True,'stream_options':{'include_usage':True}}
 req=urllib.request.Request('http://127.0.0.1:18000/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 start=time.perf_counter();first=None;usage=None;parts=[];done=False
 with urllib.request.urlopen(req,timeout=300) as resp:
  for line in resp:
   line=line.decode().strip()
   if line=='data: [DONE]':done=True;break
   if not line.startswith('data: '):continue
   obj=json.loads(line[6:])
   if 'error' in obj:raise RuntimeError(obj['error'])
   if obj.get('usage'):usage=obj['usage']
   for choice in obj.get('choices',[]):
    delta=choice.get('delta',{})
    text=(delta.get('reasoning') or delta.get('reasoning_content') or '')+(delta.get('content') or '')
    if text and first is None:first=time.perf_counter()
    parts.append(text)
 elapsed=time.perf_counter()-start;ttft=(first-start) if first is not None else elapsed
 assert done and usage and usage['completion_tokens']==n,(done,usage)
 return {'tokens':usage['completion_tokens'],'seconds':elapsed,'ttft_seconds':ttft,'end_to_end_tps':n/elapsed,'decode_tps':(n-1)/max(elapsed-ttft,.001),'output':''.join(parts)}
def save_metrics(suffix):
 text=urllib.request.urlopen('http://127.0.0.1:18000/metrics',timeout=5).read().decode()
 (root/(label+'-'+suffix+'.prom')).write_text(text)
save_metrics('before')
# Warm up each prompt before measuring cached decode performance.
samples=[]
for name,prompt in prompts:generate(prompt,32)
for repeat in range(2):
 for name,prompt in prompts:
  before=load();r=generate(prompt,192);r.update(prompt=name,repeat=repeat,background_before=before,background_after=load());samples.append(r)
  (root/(label+'-benchmark.json')).write_text(json.dumps({'label':label,'samples':samples},ensure_ascii=False,indent=2))
  print(json.dumps({k:v for k,v in r.items() if k!='output'}),flush=True)
summary={'label':label,'median_decode_tps':statistics.median(s['decode_tps'] for s in samples),'median_end_to_end_tps':statistics.median(s['end_to_end_tps'] for s in samples),'median_ttft_seconds':statistics.median(s['ttft_seconds'] for s in samples),'total_output_tokens':sum(s['tokens'] for s in samples),'background_counts':[s['background_before'].get('num_requests_running') for s in samples]}
(root/(label+'-summary.json')).write_text(json.dumps(summary,indent=2));print('SUMMARY',json.dumps(summary),flush=True)

save_metrics('after')
