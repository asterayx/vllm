"""Loopback comparison. Use with private copies on 18480 and 18481 only."""
import asyncio, httpx, collections, sys, time, json, statistics
from pathlib import Path

OLD, NEW = 18480, 18481
ports = [OLD, NEW]
audio = (Path.home() / 'aux-model-services-20261204/samples/zh.mp3').read_bytes()
requests = {
    'embedding': ('/v1/embeddings',dict(json=dict(model='Qwen3-Embedding-8B',input=['上海和北京都是城市。']))),
    'reranker': ('/v1/rerank',dict(json=dict(model='Qwen3-Reranker-4B',query='地球',documents=['地球是行星','鲸鱼是动物']))),
    'asr': ('/v1/audio/transcriptions',dict(data={'model':'Qwen3-ASR-1.7B','language':'zh'}, files={'file':('zh.mp3',audio,'audio/mpeg')})),
}
def url(port):
    return f'http://127.0.0.1:{port}'

async def main():
    counts=collections.Counter()
    async with httpx.AsyncClient(timeout=12,trust_env=False) as c:
        async def one(p,k):
            if k=='health':
                r=await c.get(url(p)+'/health')
            else:
                path,kw=requests[k]
                r=await c.post(url(p)+path,**kw)
                if r.is_success:assert r.json()[dict(embedding='data',reranker='results',asr='text')[k]]
            counts[p,k,r.status_code]+=1
        async def group(kinds):
            await asyncio.gather(*(one(p,k) for p in ports for k in kinds))
        start=time.monotonic()
        for i in range(20):
            await asyncio.sleep(max(0,start+5*i-time.monotonic()))
            await group(['health'])
            if i%5==4:print('health',i+1,counts,flush=True)
        for i in range(12):
            await asyncio.sleep(.4)
            t=time.monotonic()
            await group(['health'])
            await asyncio.sleep(max(0,t+5-time.monotonic()))
            await group(requests)
            if i%4==3:print('edge',i+1,counts,flush=True)
    assert all(status==200 for port,k,status in counts if port==NEW)
if __name__=='__main__':
    asyncio.run(main())
