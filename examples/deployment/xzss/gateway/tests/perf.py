"""Private gateway comparison against the deployed model processes."""
import os,sys,asyncio,json,time,math,statistics,collections
from pathlib import Path
import httpx
sys.path.insert(0,str(Path.home()/'aux-opt-p44'))
from test36 import call, pcm, idle, A, stats, now, metrics
from edge import requests,url,OLD,NEW

async def no_live_sessions(c):
    await idle()
    for i in range(240):
        body=(await c.get(url(8007)+'/metrics')).text
        n=next(float(l.split()[-1]) for l in body.splitlines() if l.startswith('vllm:websocket_connections_active '))
        if n==0:return
        await asyncio.sleep(1)
    raise RuntimeError('Live ASR busy')

async def chat(c,p):
    payload=dict(model='nemochonk-flash-422b-a24b-preview',temperature=0,
                 max_tokens=64,min_tokens=64,ignore_eos=True,
                 messages=[dict(role='user',content='Count steadily from one to one hundred in order.')],
                 stream=True,stream_options={'include_usage':True})
    start=now();first=None;usage=None
    async with c.stream('POST',url(p)+'/v1/chat/completions',json=payload) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: {"):continue
            row=json.loads(line[6:])
            if row.get('usage'):usage=row['usage']
            for ch in row.get('choices',[]):
                de=ch.get('delta',{})
                if first is None and (de.get('reasoning') or de.get('content') or de.get('reasoning_content')):first=now()
    assert usage and usage['completion_tokens']==64 and 'cached_tokens' in usage['prompt_tokens_details']
    assert first
    return (first-start)*1000,63/(now()-first)

async def run(live):
    results=collections.defaultdict(list)
    signal=pcm(A / 'samples' / 'zh.mp3')
    signal=(signal*3)[:204800]
    async with httpx.AsyncClient(trust_env=False,timeout=60) as c:
        async def once(p,store):
            await no_live_sessions(c)
            a,b=await chat(c,p)
            if store:
                results[p,'ttft'].append(a)
                results[p,'decode'].append(b)
            for kind,(path,kw) in requests.items():
                start=now()
                r=await c.post(url(p)+path,**kw)
                r.raise_for_status()
                dt=(now()-start)*1000
                assert r.json()[{'embedding':'data','reranker':'results','asr':'text'}[kind]]
                if store:results[p,kind].append(dt)
        if live:
            await once(8000,True)
        else:
            for p in [OLD,NEW]:await once(p,False)
            for p in [OLD,NEW,NEW,OLD]*6:
                await once(p,True)
        print('HTTP',[(k,len(v),stats(v)) for k,v in results.items()],flush=True)
        for p in ([8000] if live else [OLD,NEW,NEW,OLD]):
            await no_live_sessions(c)
            async def health():
                await asyncio.sleep(.6)
                for i in range(2):
                    if i: await asyncio.sleep(5)
                    r=await c.get(url(p)+'/health')
                    print('health during stream',p,r.status_code,flush=True)
                    if p!=OLD:assert r.status_code==200
            n=1 if live else 8
            rows=await asyncio.gather(health(),*(call(p,signal,'preview',1,640) for _ in range(n)))
            for r in rows[1:]:
                assert r['text'].strip() and r['rev']>=5
                for k in ['first','tail']:results[p,k].append(r[k])
            print('WS',p,n,'ok',stats([r['first'] for r in rows[1:]]),flush=True)
        print('summary',[(k,len(v),stats(v)) for k,v in results.items()])
        Path('live.json' if live else 'perf.json').write_text(json.dumps({str(k):v for k,v in results.items()}))
asyncio.run(run('--live' in sys.argv))
