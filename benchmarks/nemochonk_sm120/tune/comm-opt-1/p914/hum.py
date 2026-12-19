# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import dataclasses
import json
import os
import random
import statistics
from pathlib import Path

import torch
from humming import dtypes as dt
from humming.config import ComputeConfig, GemmType, LayerConfig
from humming.testing.runner import (
    KernelTestCase,
    KernelTestRunner,
    generate_random_topk_ids,
)

os.environ["HUMMING_TEST_TUNING_SOURCE"] = "heuristic"
torch.cuda.set_per_process_memory_fraction(0.13)
s = torch.cuda.Stream()
torch.cuda.set_stream(s)
out = []


def test(n, k, top):
    cfg = LayerConfig(
        shape_n=n,
        shape_k=k,
        num_experts=512,
        b_dtype=dt.float4e2m1,
        bs_dtype=dt.float8e8m0,
        a_dtype=dt.float8e4m3,
        c_dtype=dt.bfloat16,
        weight_scale_group_size=32,
        input_quant_mode="dynamic_token",
    )
    case = KernelTestCase(
        name="ML5",
        layer_config=cfg,
        compute_config=ComputeConfig(gemm_type=GemmType.INDEXED),
        top_k=top,
    )
    tiny = KernelTestRunner(
        dataclasses.replace(case, layer_config=dataclasses.replace(cfg, num_experts=16))
    )
    r = object.__new__(KernelTestRunner)
    r.test_case = case
    r.layer_config = cfg
    r.compute_config = case.compute_config
    r.device = tiny.device
    r.kernel_tensors = {}
    for key, val in tiny.kernel_tensors.items():
        if isinstance(val, torch.Tensor):
            print(key, val.shape, val.dtype)
            assert val.shape[0] == 16
            val = val.repeat((32,) + (1,) * (val.ndim - 1))
        r.kernel_tensors[key] = val
    mult = 10 // top
    shapes = [x * mult for x in (1, 4, 32, 128, 512, 1024, 2048, 4096, 8192)]
    kernels = r.prepare_kernels(tuple(shapes))[0][2]
    choices = {}
    for m in shapes:
        handle, t, _ = kernels[m][0]
        choices[
            tuple(t["block_shape"]) + tuple(t["warp_shape"]) + (t["num_stages"],)
        ] = (handle, t)
    print("choices", list(choices))
    for m in [4 * mult, 32 * mult, 2048 * mult]:
        torch.manual_seed(432 + m)
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        ids = generate_random_topk_ids(m, 512, top, device=r.device)
        data = {}
        gph = {}
        times = {}
        err = {}
        handle, t, _ = kernels[m][0]
        order = [(handle, t)] + [(h, c) for h, c in choices.values() if c != t]
        for h, c in order:
            key = (
                str(c["block_shape"])
                + " / "
                + str(c["warp_shape"])
                + " / "
                + str(c["num_stages"])
            )
            inp, kw, idx = r._prepare_problem(m, x, ids, c["block_shape"][0])
            _, z, u, v = r.prepare_inputs(inp)
            kw.update(inputs=z, input_scale=u, input_scale_2=v)
            data[key] = kw
            y = r._launch_kernel(m, kw, h)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                y = r._launch_kernel(m, kw, h)
            g.replay()
            if not gph:
                ref = y.float().clone()
            diff = float((y.float() - ref).norm() / ref.norm())
            assert diff < 0.003, (key, diff)
            err[key] = diff
            gph[key] = (g, y)
            times[key] = []
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        for i in range(11):
            for key in random.Random(i).sample(list(gph), len(gph)):
                g = gph[key][0]
                g.replay()
                a.record()
                for _j in range(5):
                    g.replay()
                b.record()
                b.synchronize()
                times[key].append(a.elapsed_time(b) * 200)
        us = {k: round(statistics.median(v[2:]), 3) for k, v in times.items()}
        print(n, k, m, us, err, flush=True)
        out.append(dict(m=m, n=n, k=k, top=top, us=us, err=err))
        Path("hum.json").write_text(json.dumps(out))


test(1792, 1536, 10)
test(1536, 1792, 1)
