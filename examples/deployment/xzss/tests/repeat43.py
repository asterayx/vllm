"""Observe natural variation on each backend, with the native path as a control."""

from test43 import *


async def run():
    await idle()
    results = {}
    for order in [("delta", "preview"), ("preview", "delta")]:
        for mode in order:
            for p in (8007, 18407):
                pairs = samples()
                totals = {}
                for i in (1, 24, 26, 29, 30):
                    a, d = pairs[i]
                    row = await call(p, d, mode)
                    ref = tokens(a["reference"], a["metric"])
                    hyp = tokens(row["text"], a["metric"])
                    totals[i] = Levenshtein.distance(ref, hyp)
                results.setdefault(str(p) + mode, []).append(totals)
    say(results)
    save("repeat43", results)


if __name__ == "__main__":
    asyncio.run(run())
