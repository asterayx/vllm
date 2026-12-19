"""Exercise the live callback without a model, including stale and failed drafts."""

import asyncio
import time
from types import SimpleNamespace as Obj
from unittest.mock import patch

import numpy as np
from vllm.entrypoints.speech_to_text.realtime import qwen_continuous as q


async def check():
    sent = []

    async def send_json(obj):
        sent.append(obj)

    conn = Obj(
        _final_sent=False,
        _is_connected=True,
        first_pcm=time.monotonic() - 1,
        final_pcm=time.monotonic(),
        audio_queue=asyncio.Queue(),
        websocket=Obj(send_json=send_json),
    )
    v = q.ContinuousPreview(conn)
    payload = np.arange(99200, dtype=np.float32)
    calls = []

    async def propose(samples):
        calls.append(samples.copy())
        return "灰" + str(len(samples))

    async def source():
        for chunk in np.array_split(payload, 31):
            yield chunk
            await asyncio.sleep(0.001)

    consumed = []
    with patch.object(q, "recognize", propose):
        async for chunk in v.tap(source()):
            consumed.extend(chunk)
            if len(consumed) == 80000:
                await v.commit("language Chinese<asr_text>定")
    assert np.array_equal(payload, np.array(consumed))
    assert np.array_equal(calls[-1], payload[80000:99200])
    assert sent[-1]["text"].startswith("定灰")
    assert all(row["revision"] == i + 1 for i, row in enumerate(sent))
    before = len(sent)
    for error in (TimeoutError(), ConnectionRefusedError(), ValueError()):
        with patch.object(q, "recognize", side_effect=error):
            await v.update(v.epoch, payload[:9000])
    assert len(sent) == before

    async def late(samples):
        await asyncio.sleep(0.01)
        return "stale"

    with patch.object(q, "recognize", late):
        task = asyncio.create_task(v.update(v.epoch, payload[:9000]))
        await asyncio.sleep(0)
        await v.commit("language Chinese<asr_text>定稿")
        await task
    await v.finish(Obj(prompt_tokens=1, completion_tokens=1, total_tokens=2))
    assert (
        len(sent) == before + 2
        and sent[-2]["stable_chars"] == 2
        and sent[-1]["text"] == "定稿"
    )
    print("sample identity, segment reset, revisions, failures and late results OK")


if __name__ == "__main__":
    asyncio.run(check())
