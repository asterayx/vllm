from test36 import *


async def streamcheck(p, tag, n=8, secs=6.4, frame=640, mode="preview"):
    await idle()
    audio = voices()
    audio = [pcm(A / "samples" / name) for name in ("zh.mp3", "en.flac")] + audio[2:]
    clips = [(a * 20)[: int(secs * 32000)] for a in audio[:n]]
    rows, out = await batch(p, clips, mode, n, 1, frame)
    gaps = []
    sgaps = []
    lat = []
    updates = []
    tracks = []
    for r in rows:
        tr = r["timeline"]
        tracks.append(tr)
        if mode == "delta":
            continue
        changed = [a for a, f, b in tr if b]
        gaps.extend(round(b - a, 2) for a, b in zip(changed, changed[1:]))
        updates.append(sum(not f for a, f, b in tr))
        prev = None
        idx = 0
        for a, f, b in tr:
            if f:
                idx += 1
                if idx * 5 <= secs:
                    lat.append(round(a - idx * 5000, 2))
                prev = None
            elif b:
                if prev:
                    sgaps.append(round(a - prev, 2))
                prev = a
    for k, vs in [
        ("gap", gaps),
        ("grayGap", sgaps),
        ("settle", lat),
        ("drafts", updates),
    ]:
        if vs:
            out[k] = stats(vs)
    out.update(gapN=len(gaps), over1s=sum(t > 1000 for t in gaps), sessions=len(rows))
    save(tag, dict(out, times=tracks))
    say(tag, {k: v for k, v in out.items() if k != "hashes"})


async def suite(p, tag):
    await idle()
    await call(p, pcm(A / "samples" / "zh.mp3"), "preview")
    await streamcheck(p, tag + "8")
    await streamcheck(p, tag + "1", 1)
    await streamcheck(p, tag + "4", 4)
    await streamcheck(p, tag + "8long", 8, 30)
    await quality36(p, "preview", tag, 8, 1)


if __name__ == "__main__":
    asyncio.run(suite(int(sys.argv[1]), sys.argv[2]))
