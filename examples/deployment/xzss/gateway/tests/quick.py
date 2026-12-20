from edge import *
import math
async def main():
    v=collections.defaultdict(list)
    async with httpx.AsyncClient(timeout=12,trust_env=False) as c:
        for i in range(65):
            for p in [OLD,NEW,NEW,OLD] if i%2==0 else [NEW,OLD,OLD,NEW]:
                for k in ['embedding','reranker']:
                    path,kw=requests[k]
                    t=time.monotonic()
                    r=await c.post(url(p)+path,**kw)
                    dt=(time.monotonic()-t)*1000
                    assert r.status_code==200 and r.json()['data' if k=='embedding' else 'results']
                    if i:v[p,k].append(dt)
                await asyncio.sleep(.025)
    for k,values in v.items():
        print(k,len(values),[round(sorted(values)[math.ceil(q*len(values))-1],2) for q in (.50,.95,.99)])
    Path("quick.json").write_text(json.dumps({str(k):data for k,data in v.items()}))
asyncio.run(main())
