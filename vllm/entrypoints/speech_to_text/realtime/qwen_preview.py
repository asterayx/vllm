"""Single-stream provisional text with exactly the native 5 s final boundaries."""

import asyncio
import re
import time
from uuid import uuid4

import numpy as np
from prometheus_client import Histogram

from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams

logger = init_logger(__name__)
FIRST = Histogram(
    "xz_asr_preview_first_seconds",
    "First PCM arrival to visible preview",
    buckets=(0.4, 0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.5, 2, 3, 5, 8),
)
TAIL = Histogram(
    "xz_asr_preview_tail_seconds",
    "Final commit receipt to transcription.done",
    buckets=(
        0.005,
        0.01,
        0.02,
        0.03,
        0.04,
        0.05,
        0.075,
        0.1,
        0.125,
        0.15,
        0.2,
        0.3,
        0.5,
        1,
        2,
    ),
)

# Query at most once per half second per API worker. A stale or failed
# observation must not authorize extra GPU work. Never delay final inference.
from urllib.request import ProxyHandler, build_opener
from prometheus_client import Counter

SKIP = Counter(
    "xz_asr_preview_skipped",
    "Drafts skipped for main-model load or unavailable metrics",
)
_lock = asyncio.Lock()
_until = 0.0
_permit = False


def _idle():
    try:
        with build_opener(ProxyHandler({})).open(
            "http://127.0.0.1:18000/metrics", timeout=0.08
        ) as resp:
            text = resp.read(2**20).decode()
        for key in ("num_requests_running", "num_requests_waiting"):
            counts = re.findall(r"^vllm:" + key + r"\{[^}]*\} (\S+)", text, re.M)
            if not counts or any(map(float, counts)):
                return False
        return True
    except (ValueError, OSError, TimeoutError):
        return False


async def _can_preview():
    global _until, _permit
    async with _lock:
        if time.monotonic() >= _until:
            try:
                _permit = await asyncio.wait_for(asyncio.to_thread(_idle), 0.05)
            except Exception:
                _permit = False
            _until = time.monotonic() + 0.45
        return _permit


async def preview(conn, queue):
    svc = conn.serving
    fixed = ""
    prompt_tokens = completion_tokens = revision = 0
    visible = False
    buf = np.empty(80000, dtype=np.float32)
    used = last = 0
    draft = ""
    next_at = 9600
    gap = None

    async def infer(commit):
        nonlocal prompt_tokens, completion_tokens, revision, visible

        async def sample():
            yield buf[:used].copy()

        async for seg in svc.transcribe_realtime(
            sample(), asyncio.Queue(), chunk_duration_ms=5000
        ):
            params = SamplingParams(
                temperature=0.0,
                max_tokens=svc.model_cls.realtime_max_tokens,
                output_kind=RequestOutputKind.CUMULATIVE
                if commit and not visible
                else RequestOutputKind.FINAL_ONLY,
            )
            conn.request_id = f"rt-{conn.connection_id}-{uuid4()}"
            result = None
            async for r in svc.engine_client.generate(
                prompt=seg.prompt, sampling_params=params, request_id=conn.request_id
            ):
                result = r
                if (
                    commit
                    and not visible
                    and r.outputs
                    and "<asr_text>" in r.outputs[0].text
                ):
                    head = re.sub(r"language\s+[^<]*?<asr_text>", "", r.outputs[0].text)
                    if head.strip():
                        visible = True
                        FIRST.observe(time.monotonic() - conn.first_pcm)
                        revision += 1
                        await conn.websocket.send_json(
                            dict(
                                type="transcription.partial",
                                revision=revision,
                                text=fixed + head,
                                stable_chars=len(fixed),
                            )
                        )
            conn.request_id = None
            if result is None or not result.outputs:
                raise RuntimeError("No ASR output")
            prompt_tokens += len(result.prompt_token_ids or [])
            part = result.outputs[0]
            completion_tokens += len(part.token_ids)
            return re.sub(r"language\s+[^<]*?<asr_text>", "", part.text)
        return ""

    async def update(commit):
        nonlocal fixed, used, last, draft, next_at, revision, visible
        if not commit:
            if not await _can_preview():
                SKIP.inc()
                return
            if conn._final_sent or not queue.empty():
                return
        if used != last:
            draft = await infer(commit)
            last = used
        text = fixed + draft
        if commit:
            fixed = text
            used = last = 0
            draft = ""
            next_at = 19200
        if not visible and text.strip():
            visible = True
            FIRST.observe(time.monotonic() - conn.first_pcm)
        revision += 1
        await conn.websocket.send_json(
            dict(
                type="transcription.partial",
                revision=revision,
                text=text,
                stable_chars=len(fixed),
            )
        )

    try:
        while True:
            try:
                chunk = (
                    await queue.get()
                    if gap is None
                    else await asyncio.wait_for(queue.get(), gap)
                )
            except asyncio.TimeoutError:
                gap = None
                if used != last and not conn._final_sent and queue.empty():
                    await update(False)
                continue
            gap = None
            if chunk is None:
                if used:
                    await update(True)
                break
            while len(chunk):
                n = min(len(chunk), len(buf) - used)
                buf[used : used + n] = chunk[:n]
                used += n
                chunk = chunk[n:]
                if used == len(buf):
                    await update(True)
            # Drop obsolete intermediate revisions if audio is already buffered.
            # A quiet tail may be predecoded. Never commit a VAD cut; only an
            # unchanged sample count can reuse that draft at final flush.
            if (
                used
                and queue.empty()
                and not conn._final_sent
                and time.monotonic() - conn.first_pcm >= 0.32
            ):
                if used >= next_at:
                    await update(False)
                    next_at = used + 25600
                elif used >= 3200 and used - last >= 3200:
                    quiet = float(np.mean(buf[used - 2400 : used] ** 2)) < 1e-5
                    if (
                        quiet
                        and used - last >= 8000
                        and float(np.max(np.abs(buf[:used]))) > 0.02
                    ):
                        gap = 0.035
                    else:
                        gap = 0.32
        await conn.websocket.send_json(
            dict(
                type="transcription.done",
                text=fixed,
                usage=dict(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                ),
            )
        )
        TAIL.observe(max(0.0, time.monotonic() - conn.final_pcm))
    except Exception:
        logger.exception("Preview transcription failed")
        if conn._is_connected:
            await conn.send_error("Preview transcription failed", "processing_error")
