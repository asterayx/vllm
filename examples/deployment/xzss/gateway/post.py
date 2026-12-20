"""Read-only, verify the first live scrapes since cutover plus gateway status."""
import json,sys,time,urllib.request,urllib.parse,collections,subprocess
from pathlib import Path
from deploy import pids,get,root,app,files,pid,unit
def query(q):
    url='http://127.0.0.1:19090/api/v1/query?'+urllib.parse.urlencode(dict(query=q))
    with urllib.request.urlopen(url,timeout=5) as res:
        return json.load(res)['data']['result']
before=json.loads((root/'pids.json').read_text())
end=time.monotonic()+180
while True:
    records=query('up{job="xz-gateway"}[5m]')
    points=records[0]['values'] if records else []
    if len(points)>=25:break
    if time.monotonic()>end:raise RuntimeError("missing samples")
    time.sleep(3)
first=points[0][0]
samples={}
for s in query('xz_backend_ready[5m]'):
    v=[x for t,x in s['values'] if t>=first]
    samples[s['metric']['backend']]=[len(v),v.count('0')]
print(time.ctime(),samples,flush=True)
for metric in ['xz_gateway_health_failures_total','xz_gateway_business_5xx_total']:
    r=query(metric+'{job="xz-gateway"}')
    print(metric,'series',len(r),'nonzero',[(s['metric']['backend'],s['value'][1]) for s in r if float(s['value'][1])])
assert all(float(x)==1 for t,x in points)
assert len(samples)==5 and min(v[0] for v in samples.values())>=23
assert pids()==before
assert all((app/name).read_bytes()==(root/'new'/name).read_bytes() for name in files)
print('gateway',pid(unit),'unchanged',before)
print(get(8000,'health'))
print('real-time clients', [l for l in get(8007,'metrics').splitlines() if l.startswith('vllm:websocket_connections_active ')])
print('scrape samples',len(points))
print('local time',time.strftime('%F %T',time.localtime(first)), time.strftime('%F %T',time.localtime(points[-1][0])))
