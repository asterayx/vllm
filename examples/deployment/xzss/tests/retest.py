from test36 import *
from long_quality import clips


async def run(p, tag, n):
    await idle()
    await call(p, pcm(A / "samples" / "zh.mp3"), "preview")
    await quality36(p, "preview", tag + "fast")
    await perf(p, "preview", tag + "20", 1, 640)
    ref = clips()
    results = []
    for i in range(n):
        await idle()
        rows, summary = await batch(p, [d for m, d, t in ref], "rolling")
        quality = {}
        for m in ("cer", "mer"):
            pairs = [
                (t, tokens(r["text"], m))
                for r, (kind, d, t) in zip(rows, ref)
                if kind == m
            ]
            err = sum(Levenshtein.distance(a, b) for a, b in pairs)
            size = sum(len(a) for a, b in pairs)
            quality[m] = [err, size, round(100 * err / size, 3)]
        item = dict(port=p, quality=quality, time=summary["elapsed"])
        results.append(item)
        say(item)
        save(tag + "long", results)
    for i in range(3):
        await perf(p, "rolling", tag + str(i), 0, 6400, 30)
    await quality36(p, "preview", tag + "paced", 8, 1)
    say("complete")


asyncio.run(run(int(sys.argv[1]), sys.argv[2], int(sys.argv[3])))
