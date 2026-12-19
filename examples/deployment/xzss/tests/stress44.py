from wire44 import *


async def run(tag):
    await idle()
    w = pcm_decode(list(packets(clip("plain", 1700))))
    ctrl = pcm_decode(list(packets(clip("twice", 2690))))
    for m in ("delta", "preview"):
        for data, label in ((w, "once"), (ctrl, "twice")):
            rows, summary = await batch(18407, [data] * 8, m, 8, 1, 3200)
            summary.pop("hashes")
            hist = collections.Counter(r["text"].count("政府的态度") for r in rows)
            say(label, m, hist, summary)
            save(tag + label + m, dict(summary, hist=hist))


if __name__ == "__main__":
    import collections

    asyncio.run(run(sys.argv[1]))
