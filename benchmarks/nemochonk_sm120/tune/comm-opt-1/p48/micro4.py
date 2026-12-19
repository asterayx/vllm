import time,subprocess as sp,os,statistics as st,collections,json,urllib.request,re
from pathlib import Path
d=Path('micro');d.mkdir(exist_ok=True)
import sys
grp=sys.argv[1]
d=Path('micro'+grp)
d.mkdir(exist_ok=True)
for tag,overrides in [('default',{}),('LL',{'NCCL_PROTO':'LL'}),('LL128',{'NCCL_PROTO':'LL128'}),('simple',{'NCCL_PROTO':'Simple'}),('tree',{'NCCL_ALGO':'allreduce:Tree'}),('ring',{'NCCL_ALGO':'allreduce:Ring'}),('1ch',{'NCCL_MAX_NCHANNELS':'1'}),('4ch',{'NCCL_MIN_NCHANNELS':'4'}),('8ch',{'NCCL_MIN_NCHANNELS':'8'}),('back',{})]:
 if (d/(tag+'.json')).exists():continue
 for _ in range(30):
  t=urllib.request.urlopen('http://127.0.0.1:18000/metrics',timeout=8).read().decode()
  x=re.findall(r'^vllm:num_requests_(?:running|waiting)\{[^}]*\} ([\d.eE+-]+)',t,re.M)
  if len(x)==2 and sum(map(float,x))==0:break
  time.sleep(2)
 else:break
 env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',NCCL_DEBUG='INFO',NCCL_DEBUG_SUBSYS='INIT,GRAPH,P2P,TUNING',NCCL_DEBUG_FILE=str(d.resolve()/(tag+'.%p.log')),NCCL_P2P_LEVEL='SYS',**overrides)
 p=sp.run(['timeout','-k','4','40','./sweep4',grp],env=env,capture_output=True,text=True)
 (d/(tag+'.out')).write_text(p.stdout+p.stderr)
 if p.returncode: print('error',tag,p.returncode,p.stderr[-180:],flush=True);continue
 data=collections.defaultdict(lambda:collections.defaultdict(list))
 for row in p.stdout.splitlines():
  if row.startswith('AR '):
   _,rank,gpu,size,j,dur=row.split();data[size][j].append(float(dur))
 assert len(data)==12 and all(len(v)==9 and all(len(t)==4 for t in v.values()) for v in data.values())
 med={size:round(st.median(max(a) for a in r.values()),2)for size,r in data.items()}
 (d/(tag+'.json')).write_text(json.dumps(dict(env=overrides,med=med)))
 print(time.strftime('%T'),tag,med,flush=True)
