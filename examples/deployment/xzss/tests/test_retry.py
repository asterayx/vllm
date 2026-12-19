"""Deterministically drive the retry path, independent of BF16 rounding."""

from types import SimpleNamespace as Obj
from unittest.mock import patch
import asyncio
import numpy as np
from vllm.entrypoints.speech_to_text.realtime import qwen_rolling as q
from vllm.entrypoints.speech_to_text.realtime import qwen_windows as win


async def check(fail):
    events = []
    calls = []
    errors = []

    async def render(inp):
        return [inp[0]]

    async def stream():
        yield np.ones(48000, dtype=np.float32)

    async def error(*args):
        errors.append(args)

    async def send_json(row):
        events.append(row)

    async def gen(prompt, sampling_params, request_id):
        calls.append(prompt)
        bad = len(calls) == 2 or (fail and len(calls) == 3)
        part = Obj(
            token_ids=[11] * 384 if bad else [9],
            finish_reason="length" if bad else "stop",
            text="POISON" * 100 if bad else "ok",
        )
        yield Obj(outputs=[part], prompt_token_ids=[1, 2, 3])

    tokenizer = Obj(encode=lambda *a, **k: [5], decode=lambda *a: "")
    svc = Obj(
        model_config=None,
        model_cls=Obj(get_placeholder_str=lambda *a: "audio"),
        renderer=Obj(render_cmpl_async=render),
        engine_client=Obj(generate=gen),
    )
    conn = Obj(
        connection_id="unit",
        serving=svc,
        websocket=Obj(send_json=send_json),
        send_error=error,
        _is_connected=True,
    )
    with (
        patch.object(q, "cached_tokenizer_from_config", return_value=tokenizer),
        patch.object(q, "parse_model_prompt", side_effect=lambda m, x: x),
        patch.object(win, "partition", side_effect=lambda x, s: x.update(fast=True)),
    ):
        await q.rolling(conn, stream(), 1000)
    assert "POISON" not in str(events)
    assert "fast" not in calls[2] and calls[2]["cache_salt"] != calls[1]["cache_salt"]
    if fail:
        assert errors and len(calls) == 3 and len(events) == 1
    else:
        assert not errors and len(calls) == 4 and "fast" not in calls[-1]
        assert events[-1]["type"] == "transcription.done" and events[-1]["text"] == "ok"
    print("clean retry", not fail, "passed")


for fail in [False, True]:
    asyncio.run(check(fail))
