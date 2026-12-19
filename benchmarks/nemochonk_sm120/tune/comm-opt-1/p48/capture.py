import time,sys,subprocess as sp,json,os,urllib.request
from pathlib import Path
A=Path(__file__).resolve().parent;D=A.parent;B=D.parents[1]
sys.path.insert(0,str(D));import apply as ap
os.chdir(A)
prof=A/'nsys'
prof.mkdir(exist_ok=False)
old=B/'launch.json'
args=json.loads(old.read_text())
assert args[args.index('--pipeline-parallel-size')+1]=='2'
assert args[args.index('--tensor-parallel-size')+1]=='4'
(A/'base-launch.json').write_bytes(old.read_bytes())
(A/'base-env.json').write_bytes((B/'tune/runtime-env.json').read_bytes())
cmd=['/usr/local/bin/nsys','profile','--sample=none','--cpuctxsw=none','--trace=cuda,nvtx','--cuda-graph-trace=node','--cuda-event-trace=false','--capture-range=cudaProfilerApi','--capture-range-end=stop','--trace-fork-before-exec=true','-o',str(prof/'full')]+args+['--profiler-config','{"profiler":"cuda"}']
def post(path,body=None):
 req=urllib.request.Request(ap.url+path,data=json.dumps(body).encode() if body else b'',headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=80) as f:return f.read()
def chat(n):
 return json.loads(post('/v1/chat/completions',dict(model='nemochonk-flash-422b-a24b-preview',messages=[dict(role='user',content='Write complete Python code to implement an LRU cache, with tests and detailed comments.')],temperature=0,seed=42,max_tokens=n,min_tokens=n,ignore_eos=True,reasoning_effort='low')))['usage']
ap.idle()
drop=Path.home()/'.config/systemd/user'/f'{ap.s}.d/p48-temp.conf'
with drop.open('x') as o:o.write('[Service]\nRestart=no\n')
try:
 ap.ctl('daemon-reload');ap.log('stop base');ap.ctl('stop',ap.s)
 (prof/'offset').write_text(str((B/'server.log').stat().st_size))
 ap.write(old,json.dumps(cmd).encode());ap.log('start profile');ap.start()
 ap.log('ready profile',chat(36))
 ap.idle()
 ap.log('collect',post('/start_profile'))
 try:ap.log('profiled',chat(64))
 finally:ap.log('end',post('/stop_profile'))
 for _ in range(25):
  if list(prof.glob('*.nsys-rep')):break
  time.sleep(1)
 ap.log('traces',list(prof.iterdir()))
finally:
 try:
  if ap.ctl('is-active',ap.s,ck=False)=='active':
   try:ap.idle()
   except Exception:pass
  ap.ctl('stop',ap.s,ck=False)
 finally:
  ap.write(old,(A/'base-launch.json').read_bytes())
  drop.unlink(missing_ok=True);ap.ctl('daemon-reload')
 ap.log('restore base');(A/'base-offset').write_text(str((B/'server.log').stat().st_size));ap.start();ap.log('base ready')
