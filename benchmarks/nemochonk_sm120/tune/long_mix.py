# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

logger = init_logger(__name__)


class LongMixScheduler(AsyncScheduler):
    """Bound decode windows on PP2 when long prefills overlap generation."""

    period = 12
    mixed = 0
    remaining = 0

    def _cadence(self, length, decodes):
        if length >= 65536 and decodes:
            return self.period, 4
        return None

    def _window(self):
        if (
            self.decode_stagger != 2
            or self.parallel_config.data_parallel_size != 1
            or self.prefill_hold is not None
            or self.prefill_kv_stopped
            or not self._inflight_prefills
        ):
            return None
        length = max(
            (
                r.num_prompt_tokens
                for r in self._inflight_prefills
                if r.is_prefill_chunk
            ),
            default=0,
        )
        decodes = sum(
            not r.is_prefill_chunk and not self._needs_no_more_steps(r)
            for r in self.running
        )
        return self._cadence(length, decodes)

    def schedule(self, throttle_prefills=False):
        window = None if throttle_prefills else self._window()
        if window is None:
            self.mixed = self.remaining = 0
            return super().schedule(throttle_prefills)
        period, slots = window
        if self.mixed >= period:
            self.mixed = 0
            self.remaining = slots
            logger.info_once("LongMix decode window active, period=%d", period)
        if not self.remaining:
            self.mixed += 1
            return super().schedule()
        self.remaining -= 1
        # Allow a bounded decode window even with requests still waiting.
        previous = self.prefill_capacity_bound
        self.prefill_capacity_bound = False
        try:
            return super().schedule(throttle_prefills=True)
        finally:
            self.prefill_capacity_bound = previous


class FrequentLongMixScheduler(LongMixScheduler):
    period = 8


class AdaptiveLongMixScheduler(FrequentLongMixScheduler):
    """Coalesce decode windows under heavy PP2 load, keeping paired steps."""

    def _cadence(self, length, decodes):
        if decodes and sum(self.get_request_counts()) > 8:
            if length >= 65536:
                return (12, 8) if decodes >= 2 else (12, 4)
            if length >= 24576 and decodes >= 4:
                return 16, 4
        return super()._cadence(length, decodes)
