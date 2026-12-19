"""Screen retry intervals with real INT8 inference on 48 windows. Estimate times with observed position-dependent costs, then recheck on WebSockets."""

from micro import *

audio = [pcm(A / "samples" / name) for name in ("zh.mp3", "en.flac")] + voices()[2:]
r = load("sense")


def one(a):
    w = np.frombuffer((a * 20)[:960000], "<i2").astype("float32") / 32768
    result = {}
    cache = {}
    for step in [200, 220, 240, 160]:
        times = []
        for j in range(6):
            i = 500
            prev = ""
            while i <= 4600:
                key = (j, i)
                if key not in cache:
                    cache[key] = decode(r, w[j * 80000 : j * 80000 + 16 * i])
                t = cache[key]
                if t and t != prev:
                    times.append(j * 5000 + i + 28 + i * 0.028)
                    prev = t
                    i += 500
                else:
                    i += step
            times.append(j * 5000 + 5105)
        result[step] = [b - a for a, b in zip(times, times[1:])]
    return result


with ThreadPoolExecutor(8) as ex:
    rows = list(ex.map(one, audio))
out = {}
for step in rows[0]:
    gaps = [g for row in rows for g in row[step]]
    out[step] = dict(gaps=stats(gaps), n=len(gaps), over1s=sum(g > 1000 for g in gaps))
say(out)
save("screen", out)
