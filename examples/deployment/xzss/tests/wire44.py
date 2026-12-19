"""Private loopback replay. Verify exact input to each 5s Qwen call using test-only digests."""

from scan44 import *
from opus43 import packets
import ctypes as C


def pcm_decode(frames):
    lib = C.CDLL("libopus.so.0")
    lib.opus_decoder_get_size.argtypes = [C.c_int]
    lib.opus_decoder_init.argtypes = [C.c_void_p, C.c_int, C.c_int]
    lib.opus_decode.argtypes = [
        C.c_void_p,
        C.c_char_p,
        C.c_int,
        C.c_void_p,
        C.c_int,
        C.c_int,
    ]
    dec = C.create_string_buffer(lib.opus_decoder_get_size(1))
    assert lib.opus_decoder_init(dec, 16000, 1) == 0
    buf = C.create_string_buffer(640)
    data = bytearray()
    for packet in frames:
        raw = base64.b64decode(packet, validate=True)
        assert lib.opus_decode(dec, raw, len(raw), buf, 320, 0) == 320
        data.extend(buf.raw)
    return bytes(data)


async def replay(
    w, codec="opus", pace=False, mode="preview", width=7, *, batch_digests=None
):
    frames = (
        list(packets(w))
        if codec == "opus"
        else [w[i : i + 640] for i in range(0, len(w), 640)]
    )
    data = pcm_decode(frames) if codec == "opus" else w
    assert len(data) == len(w)
    log = Path(sys.argv[1] + "t.log")
    offset = log.stat().st_size
    async with websockets.connect("ws://127.0.0.1:18407/v1/realtime", proxy=None) as ws:

        async def send(**kw):
            await ws.send(json.dumps(kw))

        async def recv():
            return json.loads(await asyncio.wait_for(ws.recv(), 12))

        assert (await recv())["type"] == "session.created"
        await send(
            type="session.update",
            model=M["f"],
            input_audio_format=codec,
            transcription_mode=mode,
        )
        r = await recv()
        assert r["chunk_duration_ms"] == 5000
        await send(type="input_audio_buffer.commit")
        start = now()

        async def feed():
            for i in range(0, len(frames), width):
                block = frames[i : i + width]
                if pace:
                    await asyncio.sleep(max(0, start + 0.02 * (i + len(block)) - now()))
                msg = (
                    dict(packets=block)
                    if codec == "opus"
                    else dict(audio=base64.b64encode(b"".join(block)).decode())
                )
                await send(type="input_audio_buffer.append", **msg)
            await send(type="input_audio_buffer.commit", final=True)

        sender = asyncio.create_task(feed())
        stable = ""
        raw = ""
        segments = []
        trace = []
        revision = 0
        while True:
            row = await recv()
            if row["type"] == "transcription.done":
                assert raw == row["text"] and (mode == "delta" or stable == raw)
                break
            if mode == "delta":
                assert row["type"] == "transcription.delta"
                raw += row["delta"]
                continue
            revision += 1
            assert (
                row["type"] == "transcription.partial" and revision == row["revision"]
            )
            n = row["stable_chars"]
            raw = row["text"]
            assert len(stable) <= n <= len(raw) and raw.startswith(stable)
            if n == len(raw):
                segments.append(raw[len(stable) :])
            trace.append([round(now() - start, 3), revision, n, raw])
            stable = raw[:n]
        await sender
    with log.open("rb") as fp:
        fp.seek(offset)
        got = re.findall(
            r"LAB44_SEGMENT (\d+) ([0-9a-f]{64})", fp.read().decode(errors="replace")
        )
    expected = []
    for i in range(0, len(data), 160000):
        z = np.frombuffer(data[i : i + 160000], "<i2").astype("float32") / 32768
        expected.append((str(len(z)), hashlib.sha256(z.tobytes()).hexdigest()))
    if batch_digests is None:
        assert got == expected, (got, expected)
    else:
        # Concurrent sessions share one log. The caller verifies the batch.
        batch_digests.extend(expected)
    return dict(
        text=clean(raw), segments=segments, trace=trace, verified_samples=len(data) // 2
    )


async def run():
    await idle()
    out = []
    for name, marks in [
        (
            "plain",
            [
                1400,
                1700,
                1760,
                1820,
                1940,
                2000,
                2060,
                2120,
                2180,
                2300,
                2360,
                2420,
                2480,
                2540,
            ],
        ),
        (
            "lead",
            [
                2980,
                3040,
                3400,
                3520,
                3640,
                3700,
                3760,
                3820,
                3880,
                3940,
                4000,
                4060,
                4120,
                4180,
                4240,
            ],
        ),
        ("twice", [2570, 2630, 2690, 2750, 2810, 2870, 2930, 2990]),
        ("emph", [840, 960, 1080, 1200]),
    ]:
        for ms in marks:
            for codec in ["pcm16", "opus"]:
                r = await replay(clip(name, ms), codec)
                k = overlap(*r["segments"])
                out.append(dict(name=name, ms=ms, codec=codec, k=k, **r))
                if codec == "opus" and k > 1:
                    say(name, ms, k, r["segments"])
    save(sys.argv[1] + "-wire", out)


if __name__ == "__main__":
    asyncio.run(run())
