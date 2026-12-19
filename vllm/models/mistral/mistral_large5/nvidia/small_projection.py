# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in single-sequence ML5 decode projections on SM120."""

import ctypes
import os
from functools import lru_cache

import torch

from vllm.forward_context import get_forward_context
from vllm.logger import init_logger

logger = init_logger(__name__)
_lib = os.environ.get("NEMO_DECODE_GEMV")
_rows = int(os.getenv("NEMO_DECODE_ROWS", "0")) if _lib else 0


_extended = os.environ.get("NEMO_EXTENDED_GEMV") == "1" and _rows == 4
# Additional BF16 weights verified with the same CUDA graph kernel.
_extra_shapes = {
    (7680, 5632),
    (2560, 5632),
    (1024, 5632),
    (136, 5632),
    (5632, 1536),
    (5632, 1792),
}


@lru_cache(maxsize=1)
def _op():
    op = ctypes.CDLL(_lib).compute
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    op.argtypes = [ptr] * 3 + [integer] * 4 + [ptr, integer, integer]
    op.restype = integer
    return op


def project(layer, x):
    """Use FP32 accumulation, leaving nonmatching shapes on the native path."""
    if not _lib or not isinstance(x, torch.Tensor) or x.ndim != 2:
        return None
    if (
        x.shape[0] != _rows
        or _rows not in (4, 5, 6)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not torch.cuda.is_current_stream_capturing()
    ):
        return None
    # FULL decode graph only. Check actual query count in the GDN metadata
    # so padded graphs with several requests do not use the specialization.
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return None
    gdn = next(
        (item for item in metadata.values() if hasattr(item, "num_spec_decodes")), None
    )
    if gdn is None or gdn.num_prefills or gdn.num_spec_decodes + gdn.num_decodes != 1:
        return None
    w = getattr(layer, "weight", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.ndim != 2
        or w.device != x.device
        or w.shape[1] != x.shape[1]
        or not w.is_contiguous()
        or not x.is_contiguous()
        or w.data_ptr() % 16
        or x.data_ptr() % 16
        or getattr(layer, "bias", None) is not None
    ):
        return None
    n, k = w.shape
    router = n == 512
    if not (k == 5632 and n in (40, 512, 1536, 1792)) and not (
        _extended and (n, k) in _extra_shapes
    ):
        return None
    if w.dtype != (torch.float32 if router else torch.bfloat16):
        return None
    if torch.cuda.get_device_capability(x.device) != (12, 0):
        return None
    if n == 40:
        nt, r = 512, 1
    elif n == 136:
        nt, r = 512, 4
    elif router:
        nt, r = {4: (128, 2), 5: (512, 5), 6: (256, 6)}[_rows]
    else:
        nt, r = 256, _rows
    out = torch.empty((_rows, n), dtype=w.dtype, device=x.device)
    rc = _op()(
        x.data_ptr(),
        w.data_ptr(),
        out.data_ptr(),
        _rows,
        n,
        k,
        int(router),
        torch.cuda.current_stream().cuda_stream,
        nt,
        r,
    )
    if rc:
        raise RuntimeError(f"ML5 decode projection failed with CUDA error {rc}")
    logger.info_once(
        "ML5 decode GEMV active m=%d n=%d k=%d threads=%d tile=%d", _rows, n, k, nt, r
    )
    return out
