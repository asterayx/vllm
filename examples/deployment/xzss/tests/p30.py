from phase28 import *


async def run():
    async with instance("p30", "t", profile=True, **tkw(8)) as p, client() as c:
        f = A / "samples" / "zh.mp3"
        a = (pcm(f) * 12)[:960000]
        path = X / "thirty.wav"
        path.write_bytes(wavebytes(a))
        b = await metrics(c, p)
        d = await roll(p, path)
        m = await metrics(c, p)
        say("rolling", d[:2], {k: m[k] - b[k] for k in b})
        save("p30", dict(t=d[:2], metrics={k: m[k] - b[k] for k in b}))


asyncio.run(run())
