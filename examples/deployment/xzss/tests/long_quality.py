from test36 import *


def clips():
    result = []
    items = samples()
    for m, n in [("cer", 2), ("mer", 4)]:
        rows = [(a, d) for a, d in items if a["metric"] == m]
        for i in range(0, len(rows), n):
            group = rows[i : i + n]
            data = (b"\0" * 6400).join(d for a, d in group)
            ref = tokens(" ".join(a["reference"] for a, d in group), m)
            result.append((m, data, ref))
    return result


async def main():
    # Always select the original P29 environment in this isolated reference.
    ref = clips()
    say("groups", len(ref), "seconds", [round(len(d) / 32000, 1) for m, d, t in ref])
    results = []
    async with instance("reference36", "t", **tkw(8)) as port:
        for i in range(3):
            for p in (port, 8007) if i != 1 else (8007, port):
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
                save("long_quality", results)


if __name__ == "__main__":
    asyncio.run(main())
