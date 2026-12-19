import asyncio, time, os, sys, json, re, math, statistics as stat, wave, io
from pathlib import Path
import numpy as np
import httpx

home = Path.home()
A = home / "aux-model-services-20261204"
Q = home / "asr-quality-20261204"
X = Path(__file__).resolve().parent
sys.path.insert(0, str(home / "asr-native-realtime-20261212"))
from native_probe import connect, utterance, pcm

now = time.perf_counter
M = {"r": "Qwen3-Reranker-4B", "e": "Qwen3-Embedding-8B", "f": "Qwen3-ASR-1.7B"}
ports = {"r": 8005, "e": 8004, "f": 8006, "t": 8007, "m": 18000}


def save(name, d):
    tmp = X / (name + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
    tmp.replace(X / (name + ".json"))


def read(name):
    return json.loads((X / (name + ".json")).read_text())


def say(*p):
    print(time.strftime("%T"), *p, flush=True)


def url(p):
    return "http://127.0.0.1:" + str(p)


def stats(vals):
    return [
        round(stat.median(vals), 3),
        round(sorted(vals)[math.ceil(len(vals) * 0.95) - 1], 3),
    ]


def client():
    return httpx.AsyncClient(
        timeout=150,
        trust_env=False,
        limits=httpx.Limits(max_connections=80, max_keepalive_connections=48),
    )


async def metrics(c, p):
    resp = await c.get(url(p) + "/metrics", timeout=5)
    resp.raise_for_status()
    return {
        k: sum(
            map(
                float,
                re.findall("^vllm:" + k + r"\{[^}]*\} ([.0-9eE+-]+)", resp.text, re.M),
            )
        )
        for k in [
            "num_requests_running",
            "num_requests_waiting",
            "num_preemptions_total",
            "request_queue_time_seconds_sum",
            "request_queue_time_seconds_count",
            "request_prompt_tokens_sum",
            "e2e_request_latency_seconds_sum",
            "prefix_cache_hits_total",
        ]
    }


async def idle(ps=None):
    async with client() as c:
        for _ in range(90):
            mm = await asyncio.gather(
                *(metrics(c, p) for p in (ps or [18000, 8005, 8004, 8007]))
            )
            if all(
                not m["num_requests_running"] + m["num_requests_waiting"] for m in mm
            ):
                return
            await asyncio.sleep(2)
        raise RuntimeError("busy")


pairs = [
    ("如何缓解网络拥塞？", "使用拥塞控制和流量整形，降低链路排队延迟。"),
    ("植物在哪里完成光合作用？", "绿色植物在叶绿体内利用光能合成糖类。"),
    ("哪座城市是日本的首都？", "东京是日本的首都和主要城市。"),
    ("怎样推迟火车出发日期？", "在铁路售票平台选择车票改签，重新选择乘车日期。"),
    ("Python 如何对列表排序？", "使用 list.sort 或 sorted 函数排序。"),
    ("什么时候能观测到日食？", "月球位于太阳与地球之间时能看到日食。"),
    (
        "What is a database transaction?",
        "A transaction is an atomic group of database operations.",
    ),
    (
        "What causes tides on Earth?",
        "The gravitational pull of the moon and sun causes ocean tides.",
    ),
    (
        "How can a server cache a response?",
        "A server stores the response in memory and reuses it until expiration.",
    ),
    (
        "Who composed The Four Seasons?",
        "Antonio Vivaldi wrote the violin concertos The Four Seasons.",
    ),
    (
        "How do bees make honey?",
        "Honey bees process flower nectar and evaporate water in the hive.",
    ),
    (
        "What is the boiling point of water?",
        "Pure water boils at one hundred degrees Celsius at sea level.",
    ),
]


def docs(i, n, size):
    return [
        f"ID {i:03d} {j:03d} "
        + pairs[(i + j) % len(pairs)][1]
        + " "
        + (
            "The next scheduled maintenance window starts after the last shift. Operators review status and record changes in a local log. "
            * size
        )
        for j in range(n)
    ]


async def req(c, k, p, q, d):
    b = dict(model=M[k])
    path = "/v1/embeddings" if k == "e" else "/v1/rerank"
    if k == "e":
        b.update(input=d, encoding_format="float")
    else:
        b.update(query=q, documents=d, top_n=len(d))
    t = now()
    resp = await c.post(url(p) + path, json=b)
    if resp.status_code != 200:
        raise RuntimeError((k, p, resp.status_code, len(d)))
    a = resp.json()
    rows = a["data" if k == "e" else "results"]
    assert sorted(row["index"] for row in rows) == list(range(len(d)))
    return now() - t, rows


def values(k, rows):
    return np.array(
        [
            r["embedding" if k == "e" else "relevance_score"]
            for r in sorted(rows, key=lambda v: v["index"])
        ],
        dtype=float,
    )


async def quality(c, k, p, tag):
    questions, answers = map(list, zip(*pairs))
    if k == "r":
        vv = [values(k, (await req(c, k, p, q, answers))[1]) for q in questions]
        v = np.array(vv)
        scores = v
    else:
        v = values(k, (await req(c, k, p, "", questions + answers))[1])
        assert v.shape == (24, 4096)
        assert np.max(abs(np.linalg.norm(v, axis=1) - 1)) < 0.03
        scores = v[:12] @ v[12:].T
    assert np.isfinite(v).all()
    ref = X / ("ref" + k + ".npy")
    if tag == "base" and not ref.exists():
        np.save(ref, v)
    r = np.load(ref)
    refscore = r if k == "r" else r[:12] @ r[12:].T
    hit = int(sum(scores.argmax(axis=1) == np.arange(12)))
    assert hit == 12 and np.array_equal(scores.argmax(axis=1), refscore.argmax(axis=1))
    delta = float(np.abs(r - v).max())
    cos = float(
        np.min(
            np.sum(r * v, axis=1)
            / (np.linalg.norm(r, axis=1) * np.linalg.norm(v, axis=1))
        )
    )
    top3 = float(
        np.mean(
            [
                len(set(x.argsort()[-3:]) & set(y.argsort()[-3:])) / 3
                for x, y in zip(scores, refscore)
            ]
        )
    )
    return dict(
        hit=hit, mincos=round(cos, 7), maxdiff=round(delta, 6), overlap3=round(top3, 3)
    )


async def batch(c, k, p, n, size, parallel, repeat):
    import secrets

    salt = secrets.token_hex(6)
    start = now()
    results = []
    for rep in range(repeat):
        results.extend(
            await asyncio.gather(
                *(
                    req(
                        c,
                        k,
                        p,
                        pairs[(i + rep) % 12][0],
                        [
                            salt + str(rep) + " " + v
                            for v in docs(i + rep * parallel, n, size)
                        ],
                    )
                    for i in range(parallel)
                )
            )
        )
    wall = now() - start
    return dict(
        rate=round(n * len(results) / wall, 2),
        ms=stats([t * 1000 for t, _ in results]),
        wall=round(wall, 4),
    )


async def test(k, p, tag, quick=False):
    async with client() as c:
        await batch(c, k, p, 4, 9, 1, 1)
        out = {}
        if not quick:
            out["quality"] = await quality(c, k, p, tag)
        before = await metrics(c, p)
        for name, n, sz, par, reps in [
            ("one", 1, 10, 1, 12),
            ("list", 32, 10, 1, 4),
            ("burst", 16, 10, 8, 3),
            ("long", 8, 80, 2, 2),
        ]:
            out[name] = await batch(c, k, p, n, sz, par, reps if not quick else 1)
        after = await metrics(c, p)
        diff = {a: round(after[a] - b, 5) for a, b in before.items()}
        out["metrics"] = diff
        assert not diff["num_preemptions_total"]
        save(tag + k, out)
        say(
            tag + k,
            out.get("quality"),
            *(out[a]["rate"] for a in ("one", "list", "burst", "long")),
            out["burst"]["ms"],
            diff["request_queue_time_seconds_count"],
        )
        return out


async def file(c, p, path):
    blob = path.read_bytes() if isinstance(path, Path) else path
    t = now()
    resp = await c.post(
        url(p) + "/v1/audio/transcriptions",
        data={"model": M["f"], "response_format": "verbose_json"},
        files={
            "file": (
                "audio" + (path.suffix if isinstance(path, Path) else ".wav"),
                blob,
            )
        },
    )
    resp.raise_for_status()
    data = resp.json()
    assert data["text"]
    return now() - t, data["duration"], data["text"]


async def rt(p, path, ms=None, pace=False):
    a = pcm(path)
    ws = await connect(f"ws://127.0.0.1:{p}/v1/realtime", ms)
    try:
        r = await utterance(ws, a, pace)
        assert r["text"].strip()
        return (
            r["total_seconds"],
            r["audio_seconds"],
            r["text"],
            r["first_text_seconds"],
        )
    finally:
        await ws.close()


def wavebytes(audio):
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(audio)
    return f.getvalue()


async def asr(k, p, tag, quick=False, ms=None):
    paths = [A / "samples" / x for x in ("zh.mp3", "en.flac")]
    async with client() as c:

        async def go(path, pace=False):
            return await (file(c, p, path) if k == "f" else rt(p, path, ms, pace))

        await go(paths[0])
        out = {}
        for par in [1, 2] if quick else [1, 2, 4, 8]:
            vals = []
            start = now()
            for j in range(1 if quick else (4 if par == 1 else 2)):
                vals += await asyncio.gather(
                    *(go(paths[(i + j) % 2]) for i in range(par))
                )
            out[str(par)] = dict(
                speed=round(sum(v[1] for v in vals) / (now() - start), 3),
                times=stats([v[0] for v in vals]),
            )
        if not quick:
            if k == "t":
                out["first"] = [round((await go(path, True))[3], 3) for path in paths]
            else:
                dt, dur, _ = await file(c, p, wavebytes(pcm(paths[1]) * 8))
                out["long"] = round(dur / dt, 3)
        save(tag + k, out)
        say(tag + k, out)
        return out


async def main():
    tag, ks = sys.argv[1:3]
    await idle()
    for k in ks:
        p = int(sys.argv[3]) if len(sys.argv) > 3 else ports[k]
        await (test(k, p, tag) if k in "er" else asr(k, p, tag))


if __name__ == "__main__":
    asyncio.run(main())
