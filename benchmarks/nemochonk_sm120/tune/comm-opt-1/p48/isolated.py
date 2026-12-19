from pathlib import Path
import sys,os,shutil,time,json,subprocess as sp
a=Path(__file__).resolve().parent;d=a.parent;b=d.parents[1]
os.chdir(d);sys.path.insert(0,str(d))
tag=sys.argv[1];target=tag+'iso';out=d/target
out.mkdir(exist_ok=True)
shutil.copy2(d/tag/'offset',out/'offset')
if not (d/(target+'.monitor')).exists():(d/(target+'.monitor')).symlink_to(d/(tag+'.monitor'))
__file__=str(d/'bench.py')
src=(d/'bench.py').read_text().split("if mode!='extra':")[0]
src=src.replace("'prompt_tokens_total'","'prompt_tokens_total','generation_tokens_total'").replace("j=D/(name+'.prompts')","j=f/(name+str(attempt)+'.prompts')")
sys.argv=[__file__,target,'extra']
exec(compile(src,__file__,'exec'))
path=out/'results.jsonl'
def idle():
 for i in range(120):
  n=metrics()
  if n['num_requests_running']==n['num_requests_waiting']==0:
   time.sleep(.6)
   n=metrics()
   if n['num_requests_running']==n['num_requests_waiting']==0:return n
  time.sleep(1.5)
 raise RuntimeError('busy')
def measure(case,size,count,limit):
 prev=path.read_bytes()if path.exists()else b''
 if case in [json.loads(x)['case']for x in prev.splitlines()]:return
 global attempt
 for attempt in range(limit):
  before=idle()
  if case!='short' and attempt==0 and (d/(case+'.prompts')).exists():
   shutil.copy2(d/(case+'.prompts'),out/(case+'0.prompts'))
  if case=='128x8':
   for _ in range(15):
    before=idle()
  if case=='short':short()
  else:test(case,size,count)
  row=json.loads(path.read_text().splitlines()[-1])
  after=metrics()
  good=after['num_requests_running']==after['num_requests_waiting']==0
  if case=='short':
   good=good and sum(row['background'])==0 and after['generation_tokens_total']-before['generation_tokens_total']==1248
  else:
   val=row['metrics']
   good=good and val['prefix_cache_hits_total']==0 and val['prompt_tokens_total']==sum(r['tokens']for r in row['requests']) and val['generation_tokens_total']==256*count
  if good or (case=='128x8' and attempt==limit-1):
   print('CLEAN' if good else 'MIXED',case,flush=True)
   return
  with open(out/'excluded.jsonl','a') as h:h.write(json.dumps(row)+'\n')
  path.write_bytes(prev)
  print('background traffic',case,attempt,flush=True)
  time.sleep(2)
 raise RuntimeError('traffic persisted '+case)
def summarize():sp.run([sys.executable,'analyze.py',target],check=True)
if not (out/'main.done').exists():
 for case,size,count in [('short',0,0),('8x8',8192,8),('single32',32768,1),('single128',131072,1),('32x8',32768,8),('8x8b',8192,8),('8x8c',8192,8)]:
  measure(case,size,count,5)
 idle();script(B/'tune/quality.py','comm_'+target)
 save(dict(case='quality',passed=12));summarize()
 (out/'main.done').touch()
 print('ISOLATED_DONE',flush=True)
if not (out/'valid.done').exists():
 for file,args in [('steady.py',[target,'4']),('transition.py',[target]),('validate-final.py',[target])]:
  idle();sp.run([sys.executable,'-u',str((d if file=='validate-final.py' else a)/file),*args],check=True)
 (out/'valid.done').touch()
for case,size,count in [('repeat_single32',32768,1),('repeat_single128',131072,1),('repeat_32x8',32768,8),('128x8',131072,8)]:
 measure(case,size,count,3 if case!='128x8' else 1)
summarize()
sp.run([sys.executable,'check.py',target],check=True)
(out/'extra.done').touch()
print('ALL_CHECKED',target,flush=True)
