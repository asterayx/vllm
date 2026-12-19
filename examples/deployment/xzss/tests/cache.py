from phase28 import *
from hashlib import sha256


async def run(tag):
    async with instance(tag, "t", **tkw(8)) as p, client() as c:
        for tag in ["ref", "p31", "p32"]:
            (X / "stage").write_text(tag)
            path = X / "thirty.wav"
            await roll(p, A / "samples" / "zh.mp3")
            b = await metrics(c, p)
            out = {}
            for width in [1, 8]:
                vals = []
                for step in range(3 if width == 1 else 2):
                    t = now()
                    rows = await asyncio.gather(*(roll(p, path) for _ in range(width)))
                    vals.append(
                        [
                            round(now() - t, 4),
                            [sha256(r[2].encode()).hexdigest()[:16] for r in rows],
                        ]
                    )
                m = await metrics(c, p)
                out[width] = dict(
                    rows=vals, metrics={k: round(m[k] - b[k], 5) for k in b}
                )
                b = m
                say(tag, width, out[width])
                save(tag, out)


for tag in sys.argv[1:]:
    try:
        asyncio.run(run(tag))
    except Exception:
        raise
