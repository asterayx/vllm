# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reject unsafe cross-layer norm offload before allocating Ergo weights."""

import pytest

from vllm.config.offload import OffloadConfig, PrefetchOffloadConfig, UVAOffloadConfig
from vllm.models.ergo.offload import validate_ergo_offload


def test_disabled_offload():
    validate_ergo_offload(OffloadConfig())


@pytest.mark.parametrize("backend", ["auto", "prefetch", "ergo_expert_cache"])
def test_expert_prefetch(backend):
    validate_ergo_offload(
        OffloadConfig(
            offload_backend=backend,
            prefetch=PrefetchOffloadConfig(
                offload_group_size=8, offload_params={"feed_forward.experts"}
            ),
        )
    )


@pytest.mark.parametrize(
    "params",
    [set(), {"weight"}, {"attention_norm"}, {"feed_forward.experts", "attention_norm"}],
)
def test_reject_unsafe_prefetch(params):
    with pytest.raises(ValueError, match="Cross-layer attention norms"):
        validate_ergo_offload(
            OffloadConfig(
                prefetch=PrefetchOffloadConfig(
                    offload_group_size=8, offload_params=params
                )
            )
        )


def test_reject_uva():
    with pytest.raises(ValueError, match="UVA is not supported"):
        validate_ergo_offload(OffloadConfig(uva=UVAOffloadConfig(cpu_offload_gb=8)))


def test_expert_cache_protects_hits_from_eviction():
    from vllm.model_executor.offloader.ergo_expert_cache import ExpertSlots

    cache = ExpertSlots(3)
    assert cache.acquire(0, [0, 1, 2]) == [(0, 0, True), (1, 1, True), (2, 2, True)]
    # The first requested miss must not evict a later requested hit.
    assert cache.acquire(0, [3, 0, 1]) == [(3, 2, True), (0, 0, False), (1, 1, False)]
    # Identically numbered experts from another layer contain different weights.
    assert cache.acquire(1, [0, 0]) == [(0, 2, True)]
    assert cache.acquire(1, [0]) == [(0, 2, False)]
    assert cache.acquire(1, []) == []
    with pytest.raises(ValueError, match="exceed"):
        cache.acquire(1, [0, 1, 2, 3])
