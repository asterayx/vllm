from edge import *
import math
async def main():
    values=collections.defaultdict(list)
    schedule=[[OLD,NEW,18482],[18482,NEW,OLD],[NEW,OLD,18482],[18482,OLD,NEW],[OLD,18482,NEW],[NEW,18482,OLD]]
    async with httpx.AsyncClient(timeout=12,trust_env=False) as c:
        t=time.monotonic()
        for i in range(31):
            await asyncio.sleep(max(0,t+3*i-time.monotonic()))
            for order,p in enumerate(schedule[i%6]):
                path,kw=requests['embedding']
                start=time.monotonic()
                r=await c.post(url(p)+path,**kw)
                dt=1000*(time.monotonic()-start)
                assert r.status_code==200 and r.json()['data']
                if i:values[p].append([order,dt])
    for p,v in values.items():
        a=sorted(x[1] for x in v)
        print(p,len(a),[round(a[math.ceil(q*len(a))-1],2) for q in (.50,.95)],'by order',[round(statistics.median(y for x,y in v if x==o),2) for o in range(3)])
    Path('stagger.json').write_text(json.dumps(values))
asyncio.run(main())
