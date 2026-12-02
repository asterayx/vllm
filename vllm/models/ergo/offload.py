# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Safety checks for Ergo's cross-layer fused normalization and DDR offload."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config.offload import OffloadConfig


def validate_ergo_offload(config: "OffloadConfig") -> None:
    """Require async expert-only offloading; keep cross-layer norms resident.

    The preceding decoder reads the next decoder's attention_norm directly,
    outside that decoder's forward hook. Whole-layer offloading is unsafe.
    Explicit selection also preserves the small router and shared expert on GPU.
    """
    backend = config.offload_backend
    if backend == "auto":
        if config.prefetch.offload_group_size > 0:
            backend = "prefetch"
        elif config.uva.cpu_offload_gb > 0:
            backend = "uva"
        else:
            return
    if backend == "uva":
        if config.uva.cpu_offload_gb == 0:
            return
        raise ValueError(
            "Ergo DDR offload requires --offload-backend prefetch and "
            "--offload-params feed_forward.experts; UVA is not supported."
        )
    if backend in (
        "prefetch",
        "ergo_expert_cache",
    ) and config.prefetch.offload_params != {"feed_forward.experts"}:
        raise ValueError(
            "Ergo prefetch requires --offload-params feed_forward.experts. "
            "Cross-layer attention norms, router and shared expert must stay "
            "on GPU; whole-layer offloading is unsafe."
        )
