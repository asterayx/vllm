"""No model or socket required. Run using the P44 vLLM import path."""

import asyncio
import json
import os
import time
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from vllm.entrypoints.speech_to_text.realtime import qwen_continuous as q
from vllm.entrypoints.speech_to_text.realtime.qwen_boundary import (
    candidate,
    trim_count,
    SIDE,
)


def alignment(text, first):
    return json.dumps([[c, first + i * 0.18] for i, c in enumerate(text)])


left = "各州对待中央政府的态度。"
right = "政府的态度十分轻慢。"
match = candidate(left, right)
one = alignment("中央政府的态度十分", 2.0)
two = alignment("中央政府的态度政府的态度十分", 1.1)


def guard():
    assert trim_count(match, one) == 5
    for text in (
        two,
        alignment("中央政府的态度十分", 0.5),
        alignment("中央政府的态度十分", 2.6),
        alignment("地方政府的态度十分", 2.0),
        alignment("中央政府的态度非常", 2.0),
        "{}",
        "null",
        "bad",
        '[["政", NaN]]',
        None,
    ):
        assert trim_count(match, text) == 0
    for a, b in [
        ("我们可以", "以为"),
        ("word word", "word test"),
        ("好的", "好的"),
        ("大家请注意", "请注意！"),
        ("前文🙂🙂", "🙂🙂后文"),
    ]:
        assert candidate(a, b) is None


async def trial(evidence, expected):
    async def check_audio(a, *, timed):
        assert timed
        assert np.array_equal(a, signal[80000 - SIDE : 80000 + SIDE])
        if isinstance(evidence, Exception):
            raise evidence
        return evidence

    sent = []

    async def send_json(obj):
        sent.append(obj)

    conn = NS(
        _final_sent=True,
        _is_connected=True,
        first_pcm=time.monotonic(),
        final_pcm=time.monotonic(),
        audio_queue=asyncio.Queue(),
        websocket=NS(send_json=send_json),
    )
    with patch.dict(os.environ, XZ_ASR_VERIFY_BOUNDARY="1"):
        view = q.ContinuousPreview(conn)
    signal = np.arange(161280, dtype=np.float32)

    async def source():
        for i in range(0, len(signal), 2240):
            yield signal[i : i + 2240]

    raw = ""
    total = 0
    with patch.object(q, "recognize", check_audio):
        async for chunk in view.tap(source()):
            total += len(chunk)
            if total // 80000 > len(sent):
                raw += "language Chinese<asr_text>" + (left if not sent else right)
                await view.commit(raw)
        await view.commit(raw + "language Chinese<asr_text>下一段。")
        await view.finish(NS(prompt_tokens=1, completion_tokens=1, total_tokens=2))
    assert [r["text"] for r in sent] == [
        left,
        left + expected,
        left + expected + "下一段。",
        left + expected + "下一段。",
    ]
    assert all(
        r["revision"] == i + 1 and r["stable_chars"] == len(r["text"])
        for i, r in enumerate(sent[:-1])
    )


async def early():
    """Hold one ambiguous snapshot. Require independent evidence at commit."""
    sent = []

    async def send_json(obj):
        sent.append(obj)

    conn = NS(
        _final_sent=False,
        _is_connected=True,
        first_pcm=time.monotonic(),
        websocket=NS(send_json=send_json),
    )

    def preview():
        view = q.ContinuousPreview(conn)
        view.previous = view.fixed = view.last_text = left
        view.left_audio = np.zeros(SIDE, dtype=np.float32)
        view.window = np.zeros(80000, dtype=np.float32)
        return view

    with patch.dict(os.environ, XZ_ASR_VERIFY_BOUNDARY="1"):
        view = preview()
        with patch.object(q, "recognize", return_value="政府的态度。"):
            await view.update(0, view.window[:8000])
            assert not sent and view.due == 16000
            await view.update(0, view.window[:16000])
            assert sent.pop()["text"] == left + "政府的态度。"
        with patch.object(q, "recognize", side_effect=[right, one]):
            await view.update(0, view.window[:16000])
            msg = sent.pop()
            assert msg["stable_chars"] == len(left)
            assert msg["text"] == left + "十分轻慢。"
            assert view.evidence is None
        view.used = 80000
        with patch.object(q, "recognize", return_value=two):
            await view.commit("language Chinese<asr_text>" + right)
            assert sent.pop()["text"] == left + right
        view = preview()
        with patch.object(q, "recognize", return_value="现在开始。"):
            await view.update(0, view.window[:8000])
            assert sent.pop()["text"] == left + "现在开始。"
        with patch.object(q, "recognize", side_effect=[right, TimeoutError()]):
            await view.update(0, view.window[:16000])
            assert sent.pop()["text"] == left + right
    with patch.dict(os.environ, XZ_ASR_VERIFY_BOUNDARY="0"):
        view = preview()
        with patch.object(q, "recognize", return_value="政府的态度。"):
            await view.update(0, view.window[:8000])
            assert sent.pop()["text"] == left + "政府的态度。"



async def main():
    await early()
    guard()
    for e in [
        two,
        "bad",
        TimeoutError(),
        ConnectionRefusedError(),
        asyncio.IncompleteReadError(b"", 4),
    ]:
        await trial(e, right)
    await trial(one, "十分轻慢。")
    print(
        "PASS: verified overlap, deliberate repeats, time/anchor veto, malformed response, IPC failure, split frames, third commit, stable and done"
    )


if __name__ == "__main__":
    asyncio.run(main())
