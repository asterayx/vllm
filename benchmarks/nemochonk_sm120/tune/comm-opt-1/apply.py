import os,sys,json,subprocess as sp,time,urllib.request,re,traceback,fcntl
from pathlib import Path
D=Path(__file__).resolve().parent;os.chdir(D);B=D.parents[1]
lock=open('.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
s='nemochonk-flash-18000.service'; url='http://127.0.0.1:18000'
def ctl(*args,ck=True):
 return sp.run(['systemctl','--user',*args],text=True,capture_output=True,check=ck).stdout.strip()
def log(*msg):
 print(time.strftime('%T'),*msg,flush=True)
def request(p):
 return urllib.request.urlopen(url+p,timeout=4).read()
def idle():
 for j in range(60):
  v=re.findall(r'^vllm:num_requests_(?:running|waiting)\{[^}]*\} ([\d.eE+-]+)',request('/metrics').decode(),re.M)
  if len(v)==2 and sum(map(float,v))==0:
   if j>0 and prev:return
   prev=True
  else:prev=False
  time.sleep(2)
 raise RuntimeError('busy')
def write(p,b):
 q=p.with_suffix('.commtmp');q.write_bytes(b);q.replace(p)
def ready():
 for t in range(170):
  if ctl('is-active',s,ck=False)!='active':raise RuntimeError('service exited')
  try:
   request('/health')
   if 'nemochonk-flash-422b-a24b-preview' in request('/v1/models').decode():return
  except Exception:pass
  time.sleep(2)
 raise TimeoutError('load took >340s')
def config(tag):
 if tag=='original':return (D/'orig-launch.json').read_bytes(),(D/'orig-env.json').read_bytes()
 cfg=json.loads((D/(tag+'.json')).read_text())
 cmd=json.loads((D/'orig-launch.json').read_text());env=json.loads((D/'orig-env.json').read_text())
 for k,v in cfg.get('args',{}).items():
  if k not in cmd:cmd.extend([k,str(v)])
  else:cmd[cmd.index(k)+1]=str(v)
 # Keep the client usage flag when reapplying the production long profile.
 if tag.startswith("switch-long-") and "--enable-prompt-tokens-details" not in cmd:
  cmd.append("--enable-prompt-tokens-details")
 if cfg.get("sharded"):cmd.append("--enable-batch-sharded-sampling")
 if cfg.get('argmax'):
  i=cmd.index('--speculative-config')+1
  cmd[i]=json.dumps(dict(json.loads(cmd[i]),use_local_argmax_reduction=True))
 if cfg.get('diag',True):
  env.update(NCCL_DEBUG='INFO',NCCL_DEBUG_SUBSYS='INIT,GRAPH,P2P,SHM,TUNING',NCCL_DEBUG_FILE=str(D/tag/'comm.%p'))
 env.update(cfg['env']);env['TUNE_DIAG_DIR']=str(D/tag/'diag')
 return tuple((json.dumps(x,indent=2)+'\n').encode() for x in [cmd,env])
def start():
 ctl('reset-failed',s,ck=False);ctl('start',s);ready()
def bench(tag,mode):
 sp.run([sys.executable,str(D/'bench.py'),tag,mode],timeout=580,check=True)
def main():
 tag,mode=sys.argv[1:3];folder=D/tag;folder.mkdir(exist_ok=True)
 if mode!='none' and (folder/'results.jsonl').exists():raise RuntimeError('label exists')
 cmd,env=config(tag);a=B/'launch.json';b=B/'tune/runtime-env.json'
 old=(a.read_bytes(),b.read_bytes());(folder/'prev-launch').write_bytes(old[0]);(folder/'prev-env').write_bytes(old[1])
 log('idle check',tag);idle()
 drop=Path.home()/'.config/systemd/user'/f'{s}.d/comm-sweep.conf';drop.parent.mkdir(exist_ok=True,parents=True)
 with drop.open('x') as o:o.write('[Service]\nRestart=no\n')
 try:
  ctl('daemon-reload');log('stopping',tag);ctl('stop',s);write(a,cmd);write(b,env)
  (folder/'offset').write_text(str((B/'server.log').stat().st_size))
  log('loading',tag);start();pid=ctl('show',s,'-p','MainPID','--value');log('ready',tag,pid)
  if mode!='none':bench(tag,mode)
  if ctl('show',s,'-p','MainPID','--value')!=pid:raise RuntimeError('worker changed')
  request('/health');log('complete',tag)
 except BaseException:
  log('rollback',tag,traceback.format_exc());ctl('stop',s,ck=False);write(a,old[0]);write(b,old[1]);start();log('restored',tag);raise
 finally:
  drop.unlink(missing_ok=True);ctl('daemon-reload')
if __name__=='__main__':main()
