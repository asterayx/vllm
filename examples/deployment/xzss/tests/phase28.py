from speech import *
import websockets, base64
import speech


async def roll(p, path, ms=1000, pace=False):
    a = pcm(path)
    async with websockets.connect(
        f"ws://127.0.0.1:{p}/v1/realtime", proxy=None, open_timeout=10
    ) as ws:

        async def get():
            return json.loads(await asyncio.wait_for(ws.recv(), 45))

        async def put(**x):
            await ws.send(json.dumps(x))

        assert (await get())["type"] == "session.created"
        await put(
            type="session.update",
            model=M["f"],
            transcription_mode="rolling",
            input_audio_format="pcm16",
            chunk_duration_ms=ms,
        )
        assert (await get())["type"] == "session.updated"
        await put(type="input_audio_buffer.commit")
        t = now()
        first = None
        last = ""
        rev = 0

        async def send():
            for i in range(0, len(a), 6400):
                chunk = a[i : i + 6400]
                await put(
                    type="input_audio_buffer.append",
                    audio=base64.b64encode(chunk).decode(),
                )
                if pace:
                    await asyncio.sleep(len(chunk) / 32000)
            await put(type="input_audio_buffer.commit", final=True)

        s = asyncio.create_task(send())
        try:
            while True:
                e = await get()
                if e["type"] == "transcription.done":
                    assert e["text"] == last
                    await s
                    return now() - t, len(a) / 32000, last, first
                assert e["type"] == "transcription.partial" and e["revision"] == rev + 1
                rev += 1
                last = e["text"]
                if first is None and last.strip():
                    first = now() - t
        finally:
            if not s.done():
                s.cancel()
            await asyncio.gather(s, return_exceptions=True)


def tkw(n):
    return dict(seq=n, tok=1024)


async def realtime(tag, p, short=False):
    await asr("t", p, tag)
    await evaluate("t", p, tag)
    if short:
        return
    for fn, dur in [(rt, 1000), (rt, 2000), (roll, 1000)]:
        try:
            speech.rt = fn
            label = tag + fn.__name__ + str(dur)
            paths = [A / "samples" / x for x in ("zh.mp3", "en.flac")]
            vals = await asyncio.gather(*(fn(p, path, dur, True) for path in paths))
            pr = {
                "first": [round(x[3], 4) for x in vals],
                "tail": [round(x[0] - x[1], 4) for x in vals],
            }
            save(label + "paced", pr)
            say(label, pr)
            await evaluate("t", p, label, dur)
        except Exception:
            traceback.print_exc()
        finally:
            speech.rt = rt


async def main():
    await idle()
    await realtime("prior", 8007, True)
    for n in [8, 4]:
        if Path("pause").exists():
            break
        try:
            async with instance("p28s" + str(n), "t", **tkw(n)) as p:
                await realtime("p28s" + str(n), p, n == 4)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
