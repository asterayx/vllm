from pathlib import Path
import sys,os,json,urllib.request,subprocess as sp,time,re,threading,traceback
D=Path(__file__).resolve().parent;os.chdir(D);B=D.parents[1];name=sys.argv[1];f=D/name;py=sys.executable
url='http://127.0.0.1:18000'
def system():
 return sp.check_output(['systemctl','--user','show','nemochonk-flash-18000.service','-p','MainPID','-p','NRestarts','-p','ActiveState','-p','Restart','-p','UnitFileState'],text=True).strip()
def run(name,source):
 x=f/(name+'.py');x.write_text(source)
 with (f/(name+'.log')).open('w') as o:sp.run([py,str(x)],stdout=o,stderr=sp.STDOUT,timeout=420,check=True)
 print(time.strftime('%T'),name,'ok',flush=True)
initial=system();print(initial,flush=True)
run('gateway',(B/'validate.py').read_text().replace("root=Path('/home/roccen/nemochonk-deploy')","root=Path(__file__).resolve().parent"))
run('retrieval',(B/'tune/final-retrieval.py').read_text().replace("p=Path('/home/roccen/nemochonk-deploy/tune/final-load')","p=Path(__file__).resolve().parent").replace('8192,32768,131072','8192,32768,131072,262144'))
ret=json.loads((f/'retrieval-results.json').read_text())
for x in ret:
 assert x.get('done') and x.get('correct_codes')==3,x.get('target_context')
 answer=x['content'].strip()
 if answer.startswith('```'):answer=answer.split('\n',1)[1].rsplit('```',1)[0].strip()
 assert json.loads(answer)==x['expected_codes']
run('shared',(B/'tune/cache-test.py').read_text().replace("t/'final-load/shared-prefix.json'","Path(__file__).resolve().parent/'shared-prefix.json'"))
assert initial==system()

run('compatibility',(B/'perf/final-smoke.py').read_text().replace("root=Path('/home/roccen/nemochonk-deploy')","root=Path(__file__).resolve().parent").replace('perf/compatibility-final.json','compatibility-final.json'))
assert initial==system()
print('VALIDATION_PASSED',flush=True)
