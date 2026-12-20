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
                 max_tokens=192,min_tokens=192,ignore_eos=True,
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
    assert usage and usage['completion_tokens']==192 and 'cached_tokens' in usage['prompt_tokens_details']
    assert first
    return (first-start)*1000,191/(now()-first)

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
            for kind,(path,kw) in list(requests.items())*2:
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
            for p in [NEW,OLD,OLD,NEW]*10:
                await once(p,True)
        print('HTTP',[(k,len(v),stats(v)) for k,v in results.items()],flush=True)
        Path('more.json').write_text(json.dumps({str(k):v for k,v in results.items()}))
asyncio.run(run(False))
