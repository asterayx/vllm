"""Nonblocking CPU drafts for native 5 s Qwen3-ASR segments."""

import asyncio
import os
import struct
import time

import numpy as np
from prometheus_client import Counter, Histogram

from .qwen_boundary import EDGE, HAN, SIDE, TIMED, candidate, trim_count
from .qwen_preview import Preview

GAP = Histogram(
    "xz_asr_preview_gap_seconds",
    "Gap between changed visible snapshots, including commits and pauses",
    buckets=(0.25, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.5, 2, 3, 5, 10),
)
MISSED = Counter("xz_asr_cpu_draft_missed", "CPU preview unavailable or timed out")
SEGMENT = 80000
STEP = 8000
RETRY = 3200


async def recognize(samples, *, timed=False):
    reader, writer = await asyncio.open_unix_connection(
        os.environ["XZ_ASR_DRAFT_SOCKET"]
    )
    try:
        writer.write(
            struct.pack("!I", len(samples) | (TIMED if timed else 0))
            + samples.astype("<f4", copy=False).tobytes()
        )
        await writer.drain()
        (n,) = struct.unpack("!I", await reader.readexactly(4))
        if n > 8192:
            raise ValueError("Invalid draft length")
        return (await reader.readexactly(n)).decode("utf-8").strip()
    finally:
        writer.close()


class ContinuousPreview(Preview):
    def __init__(self, conn):
        super().__init__(conn)
        self.pending = None
        self.epoch = 0
        self.last_text = ""
        self.changed_at = None
        self.due = STEP
        self.sending = asyncio.Lock()
        self.verify = os.getenv("XZ_ASR_VERIFY_BOUNDARY") == "1"
        self.raw_end = 0
        self.previous = ""
        self.left_audio = None
        self.window = None
        self.used = 0
        self.evidence = None

    async def emit(self, text):
        async with self.sending:
            await super().emit(text)
            if text != self.last_text and text.strip():
                now = time.monotonic()
                if self.changed_at is not None:
                    GAP.observe(now - self.changed_at)
                self.changed_at = now
            self.last_text = text

    def invalidate(self):
        self.epoch += 1
        if self.pending and not self.pending.done() and not self.sending.locked():
            self.pending.cancel()
        self.pending = None

    async def commit(self, raw):
        self.invalidate()
        if not self.verify or self.window is None:
            await super().commit(raw)
            return
        # Native generation is cumulative. Keep its cursor separate from
        # the displayed prefix, whose length may be shorter after a correction.
        new = self.clean(raw[self.raw_end :])
        self.raw_end = len(raw)
        samples = self.window[: self.used]
        new = await self.checked(new, samples, final=True)
        self.fixed += new
        self.previous = new
        self.left_audio = samples[-SIDE:].copy()
        self.evidence = None
        await self.emit(self.fixed)

    async def checked(self, new, samples, *, final):
        match = candidate(self.previous, new)
        if not match or self.left_audio is None or len(self.left_audio) != SIDE:
            return new
        if self.evidence is None:
            if len(samples) < 8000 or (not final and len(samples) < 2 * STEP):
                return new
            epoch = self.epoch
            joined = np.concatenate((self.left_audio, samples[:SIDE]))
            try:
                evidence = await asyncio.wait_for(recognize(joined, timed=True), 0.25)
            except (
                OSError,
                asyncio.IncompleteReadError,
                ValueError,
                RuntimeError,
                TimeoutError,
            ):
                MISSED.inc()
                return new
            if self.epoch != epoch:
                return new
            # Keep the one-second check provisional. Use the usual longer
            # window for later drafts and for the official segment.
            if not final and len(samples) < 24000:
                return new[trim_count(match, evidence) :]
            # An early look can lack the right-hand context. Give the final
            # a chance to check the complete window instead of caching a miss.
            if not final and len(samples) < 32000 and not trim_count(match, evidence):
                return new
            self.evidence = evidence
        return new[trim_count(match, self.evidence) :]

    async def update(self, epoch, samples):
        try:
            draft = await asyncio.wait_for(recognize(samples), 0.34)
            if (
                epoch != self.epoch
                or self.conn._final_sent
                or not self.conn._is_connected
            ):
                return
            if self.verify:
                # The first half-second can echo the entire committed suffix.
                # Wait for context once, never suppress a commit on text alone.
                word = draft.rstrip(EDGE)
                if (
                    len(samples) < 2 * STEP
                    and 4 <= len(word) <= 8
                    and HAN.fullmatch(word)
                    and self.previous.rstrip(EDGE).endswith(word)
                ):
                    self.due = 2 * STEP
                    return
                draft = await self.checked(draft, samples, final=False)
                if (
                    epoch != self.epoch
                    or self.conn._final_sent
                    or not self.conn._is_connected
                ):
                    return
            if not draft or self.fixed + draft == self.last_text:
                self.due = len(samples) + RETRY
                return
            await self.emit(self.fixed + draft)
        except (
            OSError,
            asyncio.IncompleteReadError,
            ValueError,
            RuntimeError,
            TimeoutError,
        ):
            MISSED.inc()

    async def tap(self, stream):
        buf = np.empty(SEGMENT, dtype=np.float32)
        self.window = buf
        used = 0
        try:
            async for chunk in stream:
                # A native segment can be decoded while this generator is suspended.
                # Discard any previous job before yielding the closing frame.
                if used + len(chunk) >= SEGMENT:
                    self.invalidate()
                    take = SEGMENT - used
                    buf[used:] = chunk[:take]
                    used = len(chunk) - take
                    self.used = SEGMENT
                    self.due = STEP
                else:
                    buf[used : used + len(chunk)] = chunk
                    used += len(chunk)
                    self.used = used
                yield chunk
                if self.used == SEGMENT:
                    if used:
                        buf[:used] = chunk[-used:]
                    self.used = used
                if (
                    used < self.due
                    or used > 73600
                    or self.conn._final_sent
                    or not self.conn.audio_queue.empty()
                    or time.monotonic() - self.conn.first_pcm < 0.30
                    or (self.pending and not self.pending.done())
                ):
                    continue
                self.due = used + STEP
                self.pending = asyncio.create_task(
                    self.update(self.epoch, buf[:used].copy())
                )
        finally:
            self.invalidate()
