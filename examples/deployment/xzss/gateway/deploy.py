"""Idle gateway-only switch. The source and candidate are private snapshots."""
from pathlib import Path
import fcntl,json,os,re,subprocess as sp,shutil,tempfile,time,urllib.request,sys
root=Path(__file__).resolve().parent
app=Path.home()/'aux-model-services-20261204'
unit='aux-model-gateway.service'
files=['native_realtime_proxy.py','gateway.py']
models=['nemochonk-flash-18000','aux-qwen3-embedding','aux-qwen3-reranker','aux-whisper-asr','aux-qwen3-asr-realtime','xz-asr-draft']
def ctl(*args):
    return sp.check_output(['systemctl','--user',*args],text=True,timeout=60).strip()
def pid(name):
    return int(ctl('show',name,'-p','MainPID','--value'))
def pids():
    return {s:pid(s) for s in models}
def get(p,path):
    with urllib.request.urlopen(f'http://127.0.0.1:{p}/{path}',timeout=3) as f:
        return f.read().decode()
def healthy():
    return json.loads(get(8000,'health'))['status']=='ok'
def channels():
    # Persistent loopback sockets are allowed only for identified, idle
    # Prometheus scrapes. Any other connection including a handshake vetoes.
    rows=sp.check_output(['ss','-ntH','state','established','(','sport','=',':8000',')'],text=True)
    with (app/'Gateway.log').open('rb') as log:
        log.seek(max(0,os.fstat(log.fileno()).st_size-64000))
        tail=log.read().splitlines()
    for row in rows.splitlines():
        rx,tx,bind,peer=row.split()[:4]
        if rx!='0' or tx!='0' or not peer.startswith('127.0.0.1:'):return False
        seen=[l for l in tail if b' '+peer.encode()+b' - ' in l][-3:]
        if len(seen)!=3 or not all(re.search(rb'GET /(?:metrics|_xz/gateway/metrics) HTTP/1.1" 200',l) for l in seen):
            return False
    return True
def sample():
    snap=[]
    for p in (8007,8004,8005,18000):
        m=get(p,'metrics')
        for k in ('num_requests_running','num_requests_waiting'):
            vals=re.findall('^vllm:'+k+r'\{[^}]*\} (\S+)',m,re.M)
            if not vals or any(map(float,vals)):return None
        if p==8007 and float(re.search(r'^vllm:websocket_connections_active (\S+)',m,re.M)[1]):return None
        snap.extend(re.findall(r'^vllm:(?:request_success_total|websocket_connections_total)(?:\{[^}]*\})? (\S+)',m,re.M))
    if not channels():return None
    return snap
def quiet():
    previous=None
    since=time.monotonic()
    for i in range(600):
        vals=sample()
        if vals and vals==previous and time.monotonic()-since>=15:return vals
        if not vals or vals!=previous:since=time.monotonic()
        previous=vals
        time.sleep(1)
    raise RuntimeError("No 15 second idle window")
def install(folder):
    for name in files:
        dest=app/name
        with tempfile.NamedTemporaryFile(dir=app,delete=False) as f:
            f.write((root/folder/name).read_bytes())
            f.flush()
            os.fsync(f.fileno())
        shutil.copymode(dest,f.name)
        os.replace(f.name,dest)
def restart(target):
    # Do not pull the unit's Wants, including the retired model.
    ctl('--job-mode=ignore-requirements','--no-block','restart',unit)
    for _ in range(140):
        try:
            if pid(unit) and pid(unit)!=initial and healthy():
                if target=='new':
                    assert 'xz_gateway_health_failures_total' in get(8000,'_xz/gateway/metrics')
                if ctl('is-active',unit)=='active':return
        except (OSError,ValueError,sp.CalledProcessError):
            pass
        time.sleep(.25)
    raise RuntimeError('gateway not ready')
if __name__=='__main__':
    lock=(root/'deploy.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
    assert sys.argv[1] in ('apply','restore')
    source,target=('old','new') if sys.argv[1]=='apply' else ('new','old')
    pinned=pids();initial=pid(unit)
    print(time.ctime(),initial,pinned,flush=True)
    assert initial and all(pinned.values())
    def unchanged():
        for file in files:
            assert (root/source/file).read_bytes()==(app/file).read_bytes()
        assert pids()==pinned and pid(unit)==initial
    unchanged()
    window=quiet()
    unchanged()
    switched=False
    try:
        install(target)
        if sample()!=window or not channels():raise RuntimeError("Traffic resumed before restart")
        print(time.ctime(),'idle, switching',target,flush=True)
        switched=True
        restart(target)
        assert pinned==pids()
        print(time.ctime(),'ready',pid(unit),get(8000,'health'),'model PIDs unchanged',flush=True)
    except BaseException:
        print(time.ctime(),'restoring',source,flush=True)
        install(source)
        if switched:
            if pid(unit):
                try:get(8000,'health')
                except OSError:
                    if not channels(): raise RuntimeError("Rollback waiting for active connections")
                else:quiet()
            initial=pid(unit)
            restart(source)
        raise
