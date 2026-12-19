"""Model-free check of preview isolation, cadence and load control."""

import asyncio
import time
from types import SimpleNamespace as Obj
from unittest.mock import patch
import numpy as np
from vllm.entrypoints.speech_to_text.realtime import qwen_preview as mod


async def check(allow):
    sent = []

    async def transmit(obj):
        sent.append(obj)

    conn = Obj(
        audio_queue=asyncio.Queue(),
        first_pcm=time.monotonic() - 1,
        final_pcm=time.monotonic(),
        websocket=Obj(send_json=transmit),
        _final_sent=False,
    )
    view = mod.Preview(conn)
    drafts = []

    async def propose(samples):
        drafts.append(len(samples))
        await view.emit(view.fixed + "tentative")

    view.draft = propose

    signal = np.arange(96000, dtype=np.float32)

    async def source():
        for x in np.array_split(signal, 30):
            yield x

    with patch.object(mod, "_can_preview", return_value=allow):
        original = [x.copy() async for x in view.tap(source())]
    assert np.array_equal(np.concatenate(original), signal)
    if allow:
        assert drafts == [9600, 35200, 16000], drafts
    else:
        assert drafts == []
    await view.commit("language Chinese<asr_text>我们")
    await view.commit("language Chinese<asr_text>我们language English<asr_text> test")
    await view.finish(Obj(prompt_tokens=1, completion_tokens=2, total_tokens=3))
    assert sent[-1]["text"] == "我们 test"
    assert sent[-2]["stable_chars"] == len(sent[-1]["text"])
    assert all(s["revision"] == i + 1 for i, s in enumerate(sent[:-1]))
    print("preview", allow, "native audio and authoritative text preserved")


async def main():
    await check(False)
    await check(True)
    for failure in [TimeoutError(), ValueError()]:
        mod._until = 0.0
        with patch.object(mod, "_idle", side_effect=failure):
            assert not await mod._can_preview()
    print("fail-closed guard OK")


asyncio.run(main())
