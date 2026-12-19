from test36 import *
import sherpa_onnx as so
from concurrent.futures import ThreadPoolExecutor


def load(kind, nt=1):
    d = next(
        a for a in X.glob("sherpa-onnx-*" + kind.split(":")[0] + "*") if a.is_dir()
    )
    kw = dict(tokens=str(d / "tokens.txt"), num_threads=nt)

    def get(k):
        paths = sorted(d.glob(k + "*.onnx"))
        return str(
            next(
                (a for a in paths if ("int8" in a.name) == ("fp" not in kind)), paths[0]
            )
        )

    if kind.startswith("sense"):
        return so.OfflineRecognizer.from_sense_voice(
            model=get("model"), use_itn=True, **kw
        )
    if kind.startswith("zip"):
        return so.OnlineRecognizer.from_transducer(
            **{k: get(k) for k in ("encoder", "decoder", "joiner")}, **kw
        )
    return so.OnlineRecognizer.from_paraformer(
        encoder=get("encoder"), decoder=get("decoder"), **kw
    )


def decode(r, w, s=None):
    if s is None:
        s = r.create_stream()
        s.accept_waveform(16000, w)
        r.decode_stream(s)
        return s.result.text.strip()
    s.accept_waveform(16000, w)
    while r.is_ready(s):
        r.decode_stream(s)
    return r.get_result(s).strip()


def run(kind, nt, width, step, waves):
    r = load(kind, nt)
    off = kind.startswith("sense")
    times = []
    first = []
    changes = []
    gaps = []
    lens = []
    total = time.process_time()
    with ThreadPoolExecutor(width) as ex:
        for j in range(0, len(waves), 8):
            w = waves[j : j + 8]
            streams = [None if off else r.create_stream() for a in w]
            prev = [""] * 8
            last = [0] * 8
            updates = [0] * 8
            low = 0
            for ms in range(step, 4801, step):
                t = now()
                outs = list(
                    ex.map(decode, [r] * 8, [a[low : ms * 16] for a in w], streams)
                )
                dur = (now() - t) * 1000
                times.append(dur)
                if not off:
                    low = ms * 16
                for i, b in enumerate(outs):
                    if b and b != prev[i]:
                        if not prev[i]:
                            first.append(ms + dur)
                        else:
                            gaps.append(ms + dur - last[i])
                        last[i] = ms + dur
                        prev[i] = b
                        updates[i] += 1
            changes.extend(updates)
            lens.extend(map(len, prev))
    out = dict(
        kind=kind,
        nt=nt,
        width=width,
        step=step,
        wall=stats(times),
        first=stats(first) if first else None,
        gap=stats(gaps) if gaps else None,
        updates=stats(changes),
        chars=stats(lens),
        cpu=round((time.process_time() - total) / (5 * len(waves) / 8), 3),
    )
    say(out)
    return out


if __name__ == "__main__":
    waves = [
        np.frombuffer(d[:160000], "<i2").astype("float32") / 32768
        for a, d in samples()
        if len(d) >= 160000
    ][:24]
    for s in sys.argv[1:]:
        k, n, w, t = s.split(",")
        run(k, int(n), int(w), int(t), waves)
