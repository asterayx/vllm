"""Verify raw 20ms mono Opus preview on a live gateway (not an Ogg container)."""

import ctypes as C
from test43 import *


def packets(data):
    lib = C.CDLL("libopus.so.0")
    lib.opus_encoder_get_size.argtypes = [C.c_int]
    lib.opus_encoder_init.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
    lib.opus_encode.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_void_p, C.c_int]
    enc = C.create_string_buffer(lib.opus_encoder_get_size(1))
    assert lib.opus_encoder_init(enc, 16000, 1, 2048) == 0
    dst = C.create_string_buffer(1275)
    for i in range(0, len(data) - 639, 640):
        n = lib.opus_encode(enc, data[i : i + 640], 320, dst, len(dst))
        assert n > 0
        yield base64.b64encode(dst.raw[:n]).decode()


async def run(p):
    await idle()
    stream = list(packets((pcm(A / "samples" / "zh.mp3") * 2)[:204800]))
    assert len(stream) == 320
    async with websockets.connect(f"ws://127.0.0.1:{p}/v1/realtime", proxy=None) as ws:

        async def recv():
            return json.loads(await asyncio.wait_for(ws.recv(), 9))

        async def send(**d):
            await ws.send(json.dumps(d))

        assert (await recv())["type"] == "session.created"
        await send(
            type="session.update",
            model=M["f"],
            transcription_mode="preview",
            input_audio_format="opus",
        )
        assert (await recv())["chunk_duration_ms"] == 5000
        await send(type="input_audio_buffer.commit")
        started = now()

        async def feed():
            for i in range(0, len(stream), 5):
                await asyncio.sleep(max(0, started + 0.02 * (i + 5) - now()))
                await send(type="input_audio_buffer.append", packets=stream[i : i + 5])
            await send(type="input_audio_buffer.commit", final=True)

        sender = asyncio.create_task(feed())
        stable = ""
        first = None
        rev = 0
        commits = []
        while True:
            row = await recv()
            stamp = round(1000 * (now() - started), 2)
            if row["type"] == "transcription.done":
                assert (
                    stable == row["text"]
                    and len(commits) == 2
                    and 5000 <= commits[0] < 5600
                )
                break
            rev += 1
            assert (
                row["type"] == "transcription.partial"
                and row["revision"] == rev
                and row["text"].startswith(stable)
            )
            if row["text"] and first is None:
                first = stamp
            if row["stable_chars"] > len(stable):
                commits.append(stamp)
            stable = row["text"][: row["stable_chars"]]
        await sender
        assert first < 1000 and rev > 6
        result = dict(first=first, commits=commits, revisions=rev)
        save("opus" + str(p), result)
        say(result)


if __name__ == "__main__":
    asyncio.run(run(int(sys.argv[1])))
