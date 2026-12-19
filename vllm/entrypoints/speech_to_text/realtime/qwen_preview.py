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


class Preview:
    """Tap the native delta path. A draft can never feed or replace final decoding."""

    def __init__(self, conn):
        self.conn = conn
        self.fixed = ""
        self.visible = False
        self.revision = self.prompts = self.completions = 0

    @staticmethod
    def clean(text):
        return re.sub(r"language\s+[^<]*?<asr_text>", "", text)

    async def emit(self, text):
        if text.strip() and not self.visible:
            self.visible = True
            FIRST.observe(time.monotonic() - self.conn.first_pcm)
        self.revision += 1
        await self.conn.websocket.send_json(dict(type="transcription.partial",
            revision=self.revision, text=text, stable_chars=len(self.fixed)))

    async def head(self, raw):
        if not self.visible and "<asr_text>" in raw and self.clean(raw).strip():
            await self.emit(self.clean(raw))

    async def commit(self, raw):
        self.fixed = self.clean(raw)
        await self.emit(self.fixed)

    async def finish(self, usage):
        await self.conn.websocket.send_json(dict(type="transcription.done", text=self.fixed,
            usage=dict(prompt_tokens=usage.prompt_tokens+self.prompts,
                completion_tokens=usage.completion_tokens+self.completions,
                total_tokens=usage.total_tokens+self.completions+self.prompts)))
        TAIL.observe(max(0., time.monotonic()-self.conn.final_pcm))

    async def draft(self, wave):
        svc = self.conn.serving
        async def sample():
            yield wave
        async for segment in svc.transcribe_realtime(sample(), asyncio.Queue(), chunk_duration_ms=5000):
            params=SamplingParams(temperature=0.,max_tokens=96,output_kind=RequestOutputKind.FINAL_ONLY)
            self.conn.request_id=f"rt-{self.conn.connection_id}-{uuid4()}"
            try:
                async for result in svc.engine_client.generate(prompt=segment.prompt,
                        sampling_params=params, request_id=self.conn.request_id):
                    self.prompts+=len(result.prompt_token_ids or [])
                    if result.outputs:
                        part=result.outputs[0]
                        self.completions+=len(part.token_ids)
                        if part.finish_reason!="length" and not self.conn._final_sent:
                            await self.emit(self.fixed+self.clean(part.text))
            finally:
                self.conn.request_id=None

    async def tap(self, stream):
        buf=np.empty(80000,dtype=np.float32)
        used=0
        next_at=9600
        async for chunk in stream:
            if self.visible:
                yield chunk
                continue
            yield chunk
            while len(chunk):
                n=min(len(chunk),len(buf)-used)
                buf[used:used+n]=chunk[:n]
                chunk=chunk[n:]
                used+=n
                if used==len(buf):
                    used=0
                    next_at=16000
            if used < next_at or used>54400 or self.conn._final_sent or not self.conn.audio_queue.empty():
                continue
            if time.monotonic()-self.conn.first_pcm<.32:
                continue
            next_at=used+25600
            if not await _can_preview():
                SKIP.inc()
            elif not self.conn._final_sent and self.conn.audio_queue.empty():
                try:
                    await self.draft(buf[:used].copy())
                except Exception:
                    logger.warning("Skipped provisional ASR result",exc_info=True)
