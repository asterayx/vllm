"""Send an async iterator of 16 kHz mono PCM16LE frames to XZSS.
Requires websockets>=15. update(text, stable_chars) replaces the entire
displayed string. Only text[:stable_chars] is committed (Unicode code points).
"""

import asyncio
import base64
import json

import websockets


async def transcribe(chunks, update, uri="ws://127.0.0.1:8000/v1/realtime"):
    async with websockets.connect(
        uri, proxy=None, open_timeout=10, close_timeout=3, max_size=4 * 1024 * 1024
    ) as ws:

        async def send(**data):
            await ws.send(json.dumps(data))

        async def receive(kind=None):
            row = json.loads(await ws.recv())
            if row["type"] == "error" or (kind and row["type"] != kind):
                raise RuntimeError("Unexpected ASR event: " + row["type"])
            return row

        await receive("session.created")
        await send(
            type="session.update",
            model="Qwen3-ASR-1.7B",
            transcription_mode="preview",
            input_audio_format="pcm16",
        )
        await receive("session.updated")
        await send(type="input_audio_buffer.commit")

        async def feed():
            async for frame in chunks:
                if not frame:
                    continue
                if len(frame) % 2:
                    raise ValueError("Expected whole signed 16-bit samples")
                for i in range(0, len(frame), 160000):
                    audio = base64.b64encode(frame[i : i + 160000]).decode("ascii")
                    await send(type="input_audio_buffer.append", audio=audio)
            await send(type="input_audio_buffer.commit", final=True)

        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(feed())
            stable = ""
            revision = 0
            while True:
                row = await receive()
                if row["type"] == "transcription.done":
                    if row["text"] != stable:
                        raise RuntimeError("Incomplete final transcript")
                    return stable
                if row["type"] != "transcription.partial":
                    raise RuntimeError("Expected a provisional transcript")
                revision += 1
                text = row["text"]
                n = row["stable_chars"]
                if (
                    row["revision"] != revision
                    or not text.startswith(stable)
                    or not len(stable) <= n <= len(text)
                ):
                    raise RuntimeError("Invalid transcript revision")
                stable = text[:n]
                update(text, n)
