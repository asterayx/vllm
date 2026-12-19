import os,sys,re,json,time,threading,statistics as st,subprocess as sp,urllib.request,concurrent.futures as cf,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;B=D.parents[1];os.chdir(D)
sys.path[:0]=[str(B/'loadtest'),str(B/'tune')]
from dataset import make_prompt,URL
from workload import generate
label,mode=sys.argv[1:3]
f=D/label;f.mkdir(exist_ok=True)
def metrics():
 s=urllib.request.urlopen(URL+'/metrics',timeout=5).read().decode()
 return {k:sum(map(float,re.findall('^vllm:'+k+r'\{[^}]*\} ([.0-9eE+-]+)',s,re.M))) for k in ['spec_decode_num_draft_tokens_total','spec_decode_num_accepted_tokens_total','num_preemptions_total','num_requests_running','num_requests_waiting','prefix_cache_hits_total','prompt_tokens_total']}
def save(row):
 print(time.strftime('%T'),label,json.dumps({k:v for k,v in row.items() if k not in ['requests']}),flush=True)
 with (f/'results.jsonl').open('a') as a:a.write(json.dumps(row)+'\n')
def test(name,size,n):
 j=D/(name+'.prompts')
 if not j.exists():
  temp=j.with_suffix('.tmp');temp.write_text(json.dumps([make_prompt(size) for i in range(n)]));temp.replace(j)
 jobs=json.loads(j.read_text());assert len(jobs)==n and abs(jobs[0][-1]-size)<=128+size*.005
 m=metrics();bar=threading.Barrier(n)
 with cf.ThreadPoolExecutor(n) as p:rows=list(p.map(lambda j:generate(j,bar),jobs))
 assert all(x['ok'] and x['first_clock'] for x in rows),[x.get('error') for x in rows]
 delta={k:v-m[k] for k,v in metrics().items()}
 wall=max(x['end_clock'] for x in rows)-min(x['start_clock'] for x in rows)
 tt=[x['ttft_s'] for x in rows]
 save(dict(case=name,n=n,tt=round(st.median(tt),4),worst=round(max(tt),4),dec=round(st.median(x['decode_tps'] for x in rows),3),out=round(256*n/wall,3),wall=round(wall,4),metrics=delta,requests=[dict(tt=x['ttft_s'],dec=x['decode_tps'],tokens=x['input_tokens'],answer_digest=hashlib.sha256((x['reasoning']+x['content']).encode()).hexdigest()[:12]) for x in rows]))
def script(file,*args):
 with (f/(file.stem+'.log')).open('w') as o:sp.run([sys.executable,str(file),*args],check=True,timeout=450,stdout=o,stderr=sp.STDOUT)
def short():
 tag='com_'+label;script(B/'perf/benchmark.py',tag);b=json.loads((B/'perf'/(tag+'-summary.json')).read_text());save(dict(case='short',dec=b['median_decode_tps'],background=b['background_counts']))
if mode!='extra':
 short()
 test('8x8',8192,8)
 test('single32',32768,1)
if mode in ['full','extra']:
 test('single128',131072,1)
 test('32x8',32768,8)
 test('8x8b',8192,8)
 test('8x8c',8192,8)
if mode!='extra':
 script(B/'tune/quality.py','comm_'+label)
 save(dict(case='quality',passed=12))
