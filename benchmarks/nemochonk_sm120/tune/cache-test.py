import sys,time,json,threading,statistics,urllib.request,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
r=Path('/home/roccen/nemochonk-deploy');t=r/'tune';sys.path.insert(0,str(r/'loadtest'));sys.path.insert(0,str(t))
from dataset import make_prompt,URL
from workload import generate
def metrics():
 s=urllib.request.urlopen(URL+'/metrics',timeout=10).read().decode()
 return {k:sum(map(float,re.findall(r'^vllm:'+k+r'\{[^}]*\} ([0-9.eE+-]+)$',s,re.M))) for k in ['prefix_cache_queries_total','prefix_cache_hits_total','num_preemptions_total']}
job=make_prompt(131072);before=metrics();warm=generate(job,threading.Barrier(1));assert warm['ok'],warm
jobs=[]
for i in range(8):
 msgs,codes,count=job;msgs=[dict(m) for m in msgs];msgs[-1]['content']+='\nRequest suffix '+str(i)+' for this shared audit log.';jobs.append((msgs,codes,count))
b=threading.Barrier(8);start=time.perf_counter()
with ThreadPoolExecutor(max_workers=8) as p:rows=list(p.map(lambda j:generate(j,b),jobs))
wall=time.perf_counter()-start;assert all(x['ok'] for x in rows),rows
after=metrics();d={'warmup':warm,'requests':rows,'median_ttft_s':statistics.median(x['ttft_s'] for x in rows),'max_ttft_s':max(x['ttft_s'] for x in rows),'batch_output_tps':2048/wall,'wall_s':wall,'before':before,'after':after}
(t/'final-load/shared-prefix.json').write_text(json.dumps(d,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in d.items() if k not in ['warmup','requests']},indent=2),flush=True)
