from phase28 import *
import hashlib


def digest(t):
    return hashlib.sha256(t.encode()).hexdigest()[:16]


def clean(t):
    return re.sub(r"language\s+[^<]*?<asr_text>", "", t)


async def call(p, data, mode, pace=0, frame=6400, delay=0):
    async with websockets.connect(
        f"ws://127.0.0.1:{p}/v1/realtime", proxy=None, open_timeout=6
    ) as ws:

        async def get():
            return json.loads(await asyncio.wait_for(ws.recv(), 20))

        async def send(**data):
            await ws.send(json.dumps(data))

        assert (await get())["type"] == "session.created"
        settings = dict(type="session.update", model=M["f"])
        if mode != "delta":
            settings.update(
                transcription_mode=mode,
                chunk_duration_ms=1000 if mode == "rolling" else 5000,
            )
        await send(**settings)
        if mode != "delta":
            assert (await get())["type"] == "session.updated"
        await send(type="input_audio_buffer.commit")
        t = now()
        end = first = None
        raw = stable = ""
        rev = 0
        timeline = []

        async def feed():
            nonlocal end
            for i in range(0, len(data), frame):
                if pace:
                    await asyncio.sleep(
                        max(0, t + pace * min(i + frame, len(data)) / 32000 - now())
                    )
                await send(
                    type="input_audio_buffer.append",
                    audio=base64.b64encode(data[i : i + frame]).decode(),
                )
            if delay:
                await asyncio.sleep(delay)
            end = now()
            await send(type="input_audio_buffer.commit", final=True)

        sender = asyncio.create_task(feed())
        try:
            while True:
                row = await get()
                event = row["type"]
                if event == "transcription.done":
                    assert raw == row["text"] and (mode != "preview" or stable == raw)
                    await sender
                    return {
                        "timeline": timeline,
                        "first": round((first - t) * 1000, 2) if first else None,
                        "tail": round((now() - end) * 1000, 2),
                        "elapsed": round(now() - t, 4),
                        "rev": rev,
                        "text": clean(raw),
                    }
                if mode == "delta":
                    assert event == "transcription.delta", event
                    raw += row["delta"]
                else:
                    assert (
                        event == "transcription.partial" and row["revision"] == rev + 1
                    ), event
                    old = raw
                    rev += 1
                    raw = row["text"]
                    assert raw.startswith(stable)
                    if mode == "preview":
                        n = row["stable_chars"]
                        assert len(stable) <= n <= len(raw)
                        stable = raw[:n]
                        timeline.append(
                            [round(1000 * (now() - t), 2), n == len(raw), raw != old]
                        )
                if (
                    not first
                    and (mode != "delta" or "<asr_text>" in raw)
                    and clean(raw).strip()
                ):
                    first = now()
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)


def samples():
    return [
        (a, pcm(Q / "samples" / a["file"]))
        for a in [
            x["sample"]
            for x in json.loads((Q / "production-evaluation.json").read_text())[
                "results"
            ]
        ]
    ]


async def batch(p, clips, m, width=8, pace=0, frame=6400, delay=0):
    t = now()
    rows = []
    for i in range(0, len(clips), width):
        rows.extend(
            await asyncio.gather(
                *(call(p, d, m, pace, frame, delay) for d in clips[i : i + width])
            )
        )
    dt = now() - t
    out = dict(
        first=stats([r["first"] for r in rows if r["first"]])
        if any(r["first"] for r in rows)
        else None,
        tail=stats([r["tail"] for r in rows]),
        elapsed=round(dt, 4),
        rt=round(sum(map(len, clips)) / 32000 / dt, 3),
        hashes=[digest(r["text"]) for r in rows],
        revs=sum(r["rev"] for r in rows),
    )
    return rows, out


async def quality36(p, m, tag, width=4, pace=0):
    items = samples()
    rows, out = await batch(p, [d for a, d in items], m, width, pace)
    for metric in ("cer", "mer"):
        pairs = [
            (tokens(a["reference"], metric), tokens(r["text"], metric))
            for (a, _), r in zip(items, rows)
            if a["metric"] == metric
        ]
        n = sum(len(x) for x, y in pairs)
        e = sum(Levenshtein.distance(x, y) for x, y in pairs)
        out[metric] = [e, n, round(100 * e / n, 3)]
    save(tag + m, out)
    say(tag, m, {k: v for k, v in out.items() if k != "hashes"})


def voices():
    items = samples()
    return [b"".join(d for _, d in items[i::8])[:960000] for i in range(8)]


async def perf(p, m, tag, pace, frame, secs=6.4, n=8, delay=0):
    audio = voices()
    if pace and m != "rolling":
        audio = [pcm(A / "samples" / n) for n in ("zh.mp3", "en.flac")] + audio[2:]
    clips = [a[: int(32000 * secs)] for a in audio[:n]]
    rows, out = await batch(p, clips, m, n, pace, frame, delay)
    out["details"] = [{k: v for k, v in r.items() if k != "text"} for r in rows]
    save(tag + m, out)
    say(tag, m, {k: v for k, v in out.items() if k not in ("hashes", "details")})


async def main(p):
    await idle()
    await call(p, pcm(A / "samples" / "zh.mp3"), "preview")
    for port, m, tag in [
        (8007, "delta", "base"),
        (p, "preview", "iso"),
        (p, "delta", "iso"),
        (8007, "rolling", "base"),
        (p, "rolling", "iso"),
    ]:
        await quality36(port, m, tag)
    for it in range(3):
        for port, tag in [(8007, "base"), (p, "iso")]:
            await perf(port, "rolling", tag + str(it), 0, 6400, 30)
    for frame in (640, 6400):
        for port, m, tag in [(8007, "delta", "base"), (p, "preview", "iso")]:
            await perf(port, m, tag + "pace" + str(frame), 1, frame)


if __name__ == "__main__":
    asyncio.run(main(18407))
