from pathlib import Path
import os,sys,json,time,statistics as st,urllib.request,re,concurrent.futures as cf,threading
a=Path(__file__).resolve().parent
d=a.parent;b=d.parents[1];root=b/'perf'
tag=sys.argv[1]
code=(root/'benchmark.py').read_text()
exec(code[code.index('prompts='):code.index('def save_metrics(')])
barrier=threading.Barrier(8)
def work(i):
 barrier.wait()
 v=generate('Test number '+str(i)+'. '+prompts[i%3][1],[64,96,128,160,192,224,256,640][i])
 v.pop('output')
 return v
assert load().get('num_requests_running')==0
with cf.ThreadPoolExecutor(max_workers=8)as ex:rows=list(ex.map(work,range(8)))
assert len(rows)==8 and all(row['ttft_seconds']>0 for row in rows)
(d/tag/'transition.json').write_text(json.dumps(rows,indent=2))
print('TRANSITION_OK',tag,[round(row['seconds'],2)for row in rows])
