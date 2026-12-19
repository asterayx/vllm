"""Supplementary continuous speech test, keeping the original untrimmed test too."""

from test43 import *


def trim(data):
    frames = (
        np.frombuffer(data[: len(data) // 640 * 640], "<i2")
        .astype(np.float32)
        .reshape(-1, 320)
    )
    rms = np.sqrt((frames**2).mean(axis=1))
    keep = (
        np.convolve((rms >= 110).astype(int), np.ones(11, dtype=int), mode="same") > 0
    )
    return frames[keep].astype("<i2").tobytes()


async def dense(p, tag):
    await idle()
    orig = voices()
    clipped = [trim(a) for a in orig]
    clips = [(a * 4)[:960000] for a in clipped]
    rows, out = await batch(p, clips, "preview", 8, 1, 640)
    gaps = []
    gray = []
    boundary = []
    for row in rows:
        stamps = [(t, stable) for t, stable, b in row["timeline"] if b]
        for (a, f), (b, g) in zip(stamps, stamps[1:]):
            gaps.append(b - a)
            if not f and not g:
                gray.append(b - a)
        finals = [t for t, stable, b in row["timeline"] if stable]
        assert len(finals) == 6, finals
        boundary.extend(t - (i + 1) * 5000 for i, t in enumerate(finals))
    out.update(
        gap=stats(gaps),
        grayGap=stats(gray),
        over1s=sum(v > 1000 for v in gaps),
        gapN=len(gaps),
        settle=stats(boundary),
        kept=round(sum(map(len, clipped)) / sum(map(len, orig)), 3),
    )
    del out["hashes"]
    say(tag, out)
    save(tag, out)


if __name__ == "__main__":
    asyncio.run(dense(int(sys.argv[1]), sys.argv[2]))
