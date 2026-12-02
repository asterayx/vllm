# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reject unsafe cross-layer norm offload before allocating Ergo weights."""

import pytest

from vllm.config.offload import OffloadConfig, PrefetchOffloadConfig, UVAOffloadConfig
from vllm.models.ergo.offload import validate_ergo_offload


def test_disabled_offload():
    validate_ergo_offload(OffloadConfig())


@pytest.mark.parametrize("backend", ["auto", "prefetch"])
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
