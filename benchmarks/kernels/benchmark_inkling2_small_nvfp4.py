# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small's real NVFP4 dimensions; isolated GPU microbench, never with serving."""

import functools
import json
import sys
from pathlib import Path

import torch

from vllm.models.inkling2.nvidia.ops import moe_sm120 as m
from vllm.models.inkling2.nvidia.ops.block_scales import swizzle_block_scales
from vllm.models.inkling2.nvidia.ops.trtllm_bmm import ExpertPlan
from vllm.triton_utils import triton

torch.manual_seed(64)
OUT = Path(sys.argv[1])
rows_out = []
configs = [
    (32, 64, 512, 4, 2),
    (32, 128, 256, 4, 3),
    (64, 64, 256, 4, 3),
    (128, 64, 256, 8, 3),
    (128, 128, 256, 8, 3),
    (64, 128, 256, 4, 3),
    (32, 128, 512, 4, 2),
]
for k in (4608, 2304):
    n = 4608
    experts = 48
    w = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device="cuda")
    ws = (torch.rand(experts, n, k // 16, device="cuda") + 0.5).to(torch.float8_e4m3fn)
    ones = torch.ones(experts, device="cuda")
    for tile, count, active in [
        (8, 1, 1),
        (8, 1, 8),
        (16, 2, 32),
        (128, 85, 48),
        (256, 170, 48),
    ]:
        max_ctas = (
            8
            if tile == 8 and active == 1
            else 50
            if tile == 8
            else 77
            if tile == 16
            else 303
        )
        plan = ExpertPlan(tile, max_ctas, (0, 0))
        nr = plan.rows
        a = torch.randint(0, 256, (nr, k // 2), dtype=torch.uint8, device="cuda")
        scales = (torch.rand(nr, k // 16, device="cuda") + 0.5).to(torch.float8_e4m3fn)
        if tile >= 128:
            scales = swizzle_block_scales(scales)
        else:
            scales = (
                scales.reshape(nr // 8, 8, k // 64, 4)
                .permute(0, 2, 1, 3)
                .reshape(nr, k // 16)
                .contiguous()
            )
        rs = torch.rand(nr, device="cuda")
        out = torch.empty(nr, n, dtype=torch.bfloat16, device="cuda")
        tiles = torch.tensor(
            list(range(active))
            + [0] * (max_ctas - active)
            + [i * tile + count for i in range(active)]
            + [0] * (max_ctas - active)
            + [active, active * tile],
            device="cuda",
            dtype=torch.int32,
        )
        valid = torch.tensor(
            [i * tile + j for i in range(active) for j in range(count)], device="cuda"
        )
        reference = m.bmm(a, scales, rs, w, ws, ones, tiles, plan, 0)[valid].clone()
        for bm, bn, bk, warps, stages in configs:
            if bm > max(32, tile):
                continue

            run = functools.partial(
                m._expert_gemm[(max_ctas, triton.cdiv(tile, bm), triton.cdiv(n, bn))],
                a,
                scales,
                rs,
                w,
                ws,
                ones,
                out,
                tiles,
                MAX_CTAS=max_ctas,
                N=n,
                K=k,
                TILE=tile,
                BM=bm,
                BN=bn,
                BK=bk,
                num_warps=warps,
                num_stages=stages,
            )

            try:
                run()
                torch.accelerator.synchronize()
                got = out[valid]
                exact = torch.equal(got, reference)
                max_abs = (got.float() - reference.float()).abs().max().item()
                # Numerical disagreement is recorded, never hidden by a relaxed check.
                times = [
                    triton.testing.do_bench_cudagraph(run, rep=50) for _ in range(3)
                ]
                r = dict(
                    n=n,
                    k=k,
                    tile=tile,
                    count=count,
                    active=active,
                    config=[bm, bn, bk, warps, stages],
                    exact=exact,
                    max_abs=max_abs,
                    ms=times,
                )
            except Exception as e:
                r = dict(
                    n=n,
                    k=k,
                    tile=tile,
                    config=[bm, bn, bk, warps, stages],
                    error=repr(e),
                )
            rows_out.append(r)
            OUT.write_text(json.dumps(rows_out, indent=2))
            print(json.dumps(r), flush=True)
        del a, scales, rs, out, reference
    del w, ws
