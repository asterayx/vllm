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

    def schedule(self, throttle_prefills=False):
        if (
            throttle_prefills
            or self.decode_stagger != 2
            or self.parallel_config.data_parallel_size != 1
            or self.prefill_hold is not None
            or self.prefill_kv_stopped
            or not self._inflight_prefills
            or not any(
                r.is_prefill_chunk and r.num_prompt_tokens >= 65536
                for r in self._inflight_prefills
            )
            or not any(
                not r.is_prefill_chunk and not self._needs_no_more_steps(r)
                for r in self.running
            )
        ):
            self.mixed = self.remaining = 0
            return super().schedule(throttle_prefills)
        if self.mixed >= self.period:
            self.mixed = 0
            self.remaining = 4
            logger.info_once("LongMix decode window active, period=%d", self.period)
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
