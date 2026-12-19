from pathlib import Path
import sys,os,statistics as st,json,re,subprocess as sp,time
D=Path(__file__).resolve().parent;os.chdir(D);B=D.parents[1];tag=sys.argv[1];f=D/tag
def load(p):return json.loads(p.read_text())
x=load(f/'report.json')
r=load(f/'retrieval-results.json')
assert len(r)==4 and all(t['done'] and t['correct_codes']==3 for t in r)
sh=load(f/'shared-prefix.json')
mon=[json.loads(l) for l in (D/(tag+'.monitor')).read_text().splitlines()]
with (B/'server.log').open('rb') as log:
 log.seek(int((f/'offset').read_text()));startup=log.read().decode(errors='replace')
service=sp.check_output(['systemctl','--user','show','nemochonk-flash-18000.service','-p','MainPID','-p','NRestarts','-p','ActiveState','-p','Restart','-p','UnitFileState'],text=True)
pids={t['pid'] for t in mon}
summary=dict(time=time.time(),service=service,sample_count=len(mon),min_free_mib=min(min(t['free']) for t in mon),max_kv_pct=max(t['kv_cache_usage_perc'] for t in mon)*100,max_running=max(t['num_requests_running']for t in mon),preemptions=max(t['num_preemptions_total'] for t in mon),pids=list(pids),errors=len(re.findall(r'CUDA out of memory|ERROR |Traceback \(most recent call last\)|NCCL WARN|illegal memory access|EngineDeadError',startup)),capacity=re.findall(r'GPU KV cache size: ([\d,]+) tokens',startup),retrieval=[dict(size=t['target_context'],correct=t['correct_codes'],s=t['first_token_s'])for t in r],shared={k:v for k,v in sh.items() if k not in ['warmup','requests']},short=x['short']['dec'])
print(json.dumps(summary,indent=2));(f/'verification.json').write_text(json.dumps(summary,indent=2))
assert summary['preemptions']==0 and summary['errors']==0 and len(pids)==1 and x['quality']['passed']==12
assert 'NRestarts=0' in service and 'Restart=on-failure' in service
