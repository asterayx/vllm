"""Install an already checked scrape job and dashboard without restarting either service."""
from pathlib import Path
import sys,time,json,shutil,tempfile,urllib.request,urllib.parse,os,subprocess as sp,ctypes,select
root=Path(__file__).resolve().parent
tele=Path.home()/'vllm/examples/deployment/telemetry'
prom=tele/'prometheus.yml'
dash=tele/'grafana/dashboards/vllm-qwen38-rtxpro5000.json'
orig=[root/'backup'/f.name for f in (prom,dash)]
new=[root/'telemetry'/n for n in ('scrape.yml','dashboard.json')]
container='telemetry-prometheus-1'
def query(q):
    u="http://127.0.0.1:19090/api/v1/query?"+urllib.parse.urlencode(dict(query=q))
    with urllib.request.urlopen(u,timeout=6) as f:
        return [float(s['value'][1]) for s in json.load(f)['data']['result']]
def reload_config(src):
    # Docker bind-mounts this single file. Preserve its inode.
    with prom.open('r+b') as w:
        w.write(src.read_bytes());w.truncate();w.flush();os.fsync(w.fileno())
    sp.check_call(['docker','kill','--signal=HUP',container])
def publish(src):
    lib=ctypes.CDLL(None,use_errno=True)
    fd=lib.inotify_init1(os.O_NONBLOCK)
    with tempfile.NamedTemporaryFile(dir=dash.parent,prefix='.gateway-',delete=False) as fp:
        tmp=Path(fp.name)
        fp.write(src.read_bytes());fp.flush();os.fsync(fp.fileno())
    try:
        shutil.copymode(dash,tmp)
        assert lib.inotify_add_watch(fd,os.fsencode(tmp),1)>=0
        tmp.replace(dash)
        print("dashboard read event",bool(select.select([fd],[],[],35)[0]),flush=True)
    finally:
        tmp.unlink(missing_ok=True)
        os.close(fd)
    assert dash.read_bytes()==src.read_bytes()
if __name__=='__main__':
    assert sys.argv[1] in ('apply','restore')
    apply=sys.argv[1]=='apply'
    old,target=(orig,new) if apply else (new,orig)
    assert prom.read_bytes()==old[0].read_bytes() and dash.read_bytes()==old[1].read_bytes()
    sp.run(['docker','exec','-i',container,'promtool','check','config','/dev/stdin'],input=target[0].read_bytes(),check=True)
    try:
        reload_config(target[0])
        for _ in range(45):
            time.sleep(1)
            if apply:
                if query('up{job="xz-gateway"}') != [1.0]:continue
                if query('count(xz_gateway_health_failures_total{job="xz-gateway"})') != [15.0]:continue
                if query('count(xz_gateway_business_5xx_total{job="xz-gateway"})') != [10.0]:continue
                if len(query('increase(xz_gateway_business_5xx_total{job="xz-gateway"}[5m])'))<10:continue
                time.sleep(6)
            else:
                if query('up{job="xz-gateway"}'):continue
            break
        else:raise RuntimeError('scrape verification timeout')
        if apply:
            sp.run([sys.executable,'build.py'],cwd=root/'telemetry',check=True)
        assert dash.read_bytes()==old[1].read_bytes()
        publish(target[1])
        print('metrics and dashboard verified',flush=True)
    except BaseException:
        if dash.read_bytes()==target[1].read_bytes():publish(old[1])
        if prom.read_bytes()!=old[0].read_bytes():reload_config(old[0])
        raise
