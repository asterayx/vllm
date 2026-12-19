from test36 import *
from client36 import transcribe


async def smoke(p):
    uri = f"ws://127.0.0.1:{p}/v1/realtime"
    audio = pcm(A / "samples" / "zh.mp3")

    async def feed():
        for i in range(0, len(audio), 3200):
            await asyncio.sleep(0.1)
            yield audio[i : i + 3200]

    results = []

    def update(t, n):
        results.append((t, n))

    end = await transcribe(feed(), update, uri)
    assert len(results) >= 3 and results[-1] == (end, len(end)) and end.strip()
    async with websockets.connect(uri, proxy=None) as ws:

        async def send(**d):
            await ws.send(json.dumps(d))

        assert json.loads(await ws.recv())["type"] == "session.created"
        await send(
            type="session.update",
            model=M["f"],
            transcription_mode="preview",
            chunk_duration_ms=1000,
        )
        assert json.loads(await ws.recv())["type"] == "error"
        await send(type="session.update", model=M["f"], transcription_mode="preview")
        assert json.loads(await ws.recv())["type"] == "session.updated"
        for n in [0, 32000, 160000, 0]:
            await send(type="input_audio_buffer.commit")
            if n:
                await send(
                    type="input_audio_buffer.append",
                    audio=base64.b64encode(audio[:n]).decode(),
                )
            await send(type="input_audio_buffer.commit", final=True)
            while True:
                e = json.loads(await asyncio.wait_for(ws.recv(), 8))
                if e["type"] == "transcription.done":
                    if n == 0:
                        assert not e["text"]
                    break
                assert e["type"] == "transcription.partial"
        await send(type="input_audio_buffer.commit")
        await send(
            type="input_audio_buffer.append",
            audio=base64.b64encode(audio[:160000]).decode(),
        )
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.6)
    async with client() as c:
        r = (await c.get(url(8007) + "/metrics")).text
        assert (
            float(re.search(r"^vllm:websocket_connections_active (\S+)", r, re.M)[1])
            == 0
        )
        assert (await c.get(url(8000) + "/health")).json()["status"] == "ok"
    say(
        "client, disconnect, invalid configuration, empty/repeated and exact boundary checks passed"
    )


async def main():
    await idle()
    await smoke(8000)
    for m in ("delta", "preview", "rolling"):
        await quality36(8000, m, "live")
    for m in ("delta", "preview"):
        await perf(8000, m, "livepace", 1, 640)
    for i in range(3):
        await perf(8000, "rolling", "live" + str(i), 0, 6400, 30)
    for m in ["delta", "preview"]:
        await quality36(8000, m, "paced", 8, 1)
    await idle()
    say("complete")


if __name__ == "__main__":
    asyncio.run(main())
