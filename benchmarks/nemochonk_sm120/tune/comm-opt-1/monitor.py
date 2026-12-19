import os,sys,json,subprocess as sp,urllib.request,re,time
from pathlib import Path
D=Path(__file__).resolve().parent;os.chdir(D)
def q(*args):
 return sp.check_output(args,timeout=8,text=True)
tag=sys.argv[1]
while not (D/(tag+'.stop')).exists():
 try:
  s=urllib.request.urlopen('http://127.0.0.1:18000/metrics',timeout=5).read().decode()
  x={k:sum(map(float,re.findall('^vllm:'+k+r'\{[^}]*\} ([.0-9eE+-]+)',s,re.M)))for k in ['num_requests_running','num_requests_waiting','kv_cache_usage_perc','num_preemptions_total','num_requests_swapped','prefix_cache_hits_total']}
  x['free']=[int(v) for v in q('nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits').split()]
  x['pid']=q('systemctl','--user','show','nemochonk-flash-18000.service','-p','MainPID','--value').strip()
  x['time']=time.time()
  with open(tag+'.monitor','a') as a:a.write(json.dumps(x)+'\n')
 except Exception as e:print(time.strftime('%T'),str(e),flush=True)
 time.sleep(3)
