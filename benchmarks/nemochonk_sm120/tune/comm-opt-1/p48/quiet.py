from pathlib import Path
import sys,os,time,json,statistics as st
a=Path(__file__).resolve().parent;d=a.parent
os.chdir(d)
sys.path.insert(0,str(d))
tag='rapidiso';out=d/tag
__file__=str(d/'bench.py')
src=(d/'bench.py').read_text().split("if mode!='extra':")[0]
src=src.replace("'prompt_tokens_total'","'prompt_tokens_total','generation_tokens_total'").replace("j=D/(name+'.prompts')","j=f/(name+str(attempt)+'.prompts')")
sys.argv=[__file__,tag,'extra']
exec(compile(src,__file__,'exec'))
aux=[Path.home()/('aux-model-services-20261204/'+p+'.log') for p in ['Embedding','Reranker','ASR']]+[Path.home()/'asr-realtime-20261212/engine-final.log']
def counts():
 result=[]
 for file in aux:
  with file.open('rb') as h:
   h.seek(max(0,file.stat().st_size-256000))
   data=h.read()
   result.append((data.rfind(b'POST ')+file.stat().st_size-len(data)) if b'POST 'in data else 0)
 return result
def wait_clear():
 steady=0;last=counts()
 for _ in range(100):
  m=metrics();now=counts()
  if m['num_requests_running']==m['num_requests_waiting']==0 and now==last:steady+=1
  else:steady=0
  last=now
  if steady==4:return
  time.sleep(1)
 raise RuntimeError('busy')
def save(row):
 row['post_delta']=[x!=y for x,y in zip(counts(),pre)]
 m=row['metrics']
 row['ok']=not any(row['post_delta']) and m['prefix_cache_hits_total']==0 and m['prompt_tokens_total']==sum(r['tokens']for r in row['requests']) and m['generation_tokens_total']==256*row['n'] and m['num_requests_running']==m['num_requests_waiting']==0
 rows.append(row)
 print(time.strftime('%T'),row['case'],row['tt'],row['out'],row['dec'],row['ok'],flush=True)
 (out/'quiet.json').write_text(json.dumps(rows,indent=2))
rows=[]
for size,n in [(32768,1),(131072,1),(8192,8),(8192,8),(8192,8),(32768,1),(131072,1)]:
 i=len(rows)
 for attempt in range(2):
  wait_clear();pre=counts()
  test('quiet'+str(i),size,n)
  if rows[-1]['ok']:break
print('QUIET_DONE')
