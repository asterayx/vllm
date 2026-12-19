"""Recheck the complete eight-clip batch containing the P36 vs candidate difference."""

from test43 import *


async def run():
    await idle()
    items = samples()[24:32]
    results = []

    async def case(port):
        rows, summary = await batch(port, [d for _, d in items], "preview", 8, 1)
        counts = []
        for (a, _), r in zip(items, rows):
            assert a["metric"] == "cer"
            counts.append(
                Levenshtein.distance(
                    tokens(a["reference"], "cer"), tokens(r["text"], "cer")
                )
            )
        return counts

    for i in range(3):
        p = [8007, 18407] if i % 2 == 0 else [18407, 8007]
        vals = await asyncio.gather(*(case(port) for port in p))
        results.append(dict(zip(map(str, p), vals)))
        say(i, results[-1])
        save("matched43", results)


if __name__ == "__main__":
    asyncio.run(run())
