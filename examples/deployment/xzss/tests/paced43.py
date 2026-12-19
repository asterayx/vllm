from test43 import *


async def paired(port, frame, tag):
    items = samples()

    async def measure(p):
        rows, summary = await batch(p, [d for _, d in items], "preview", 8, 1, frame)
        counts = []
        for (a, _), row in zip(items, rows):
            metric = a["metric"]
            counts.append(
                Levenshtein.distance(
                    tokens(a["reference"], metric), tokens(row["text"], metric)
                )
            )
        summary.pop("hashes")
        for m in ("cer", "mer"):
            summary[m] = sum(c for (a, _), c in zip(items, counts) if a["metric"] == m)
        return dict(summary, counts=counts)

    await idle()
    old, new = await asyncio.gather(measure(8007), measure(port))
    out = dict(old=old, new=new, frame=frame)
    save(tag, out)
    say(tag, out)


if __name__ == "__main__":
    asyncio.run(paired(18407, int(sys.argv[1]), sys.argv[2]))
