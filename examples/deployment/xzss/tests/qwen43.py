from micro import *

root = next(f for f in X.glob("sherpa-onnx-qwen3-asr-*") if f.is_dir())


def path(k):
    return str(next(root.rglob(k + "*.onnx")))


r = so.OfflineRecognizer.from_qwen3_asr(
    conv_frontend=path("conv_frontend"),
    encoder=path("encoder"),
    decoder=path("decoder"),
    tokenizer=str(next(root.rglob("vocab.json")).parent),
    num_threads=1,
    max_new_tokens=64,
)
audio = [np.frombuffer(d[:160000], "<i2").astype("float32") / 32768 for d in voices()]
results = []
decode(r, audio[0][:8000])
with ThreadPoolExecutor(8) as pool:
    for ms in (500, 4500, 500, 4500):
        start = now()
        texts = list(pool.map(decode, [r] * 8, [a[: 16 * ms] for a in audio]))
        results.append(
            dict(
                ms=ms,
                wall=round(1000 * (now() - start), 2),
                nonempty=sum(bool(t) for t in texts),
            )
        )
        say(results[-1])
save("qwen43", results)
