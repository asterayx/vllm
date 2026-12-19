# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes as c
import json
import random
import statistics as st
from pathlib import Path

import torch

op = c.CDLL(str(Path("probes.so").resolve())).project
op.argtypes = [c.c_void_p] * 3 + [c.c_int] * 4 + [c.c_void_p]
op.restype = c.c_int
torch.manual_seed(91011)
s = torch.cuda.Stream()
torch.cuda.set_stream(s)


def bench(m, n, k):
    head = n == 65536
    reps = max(2, min(30, 110000000 // (n * k)))
    w = torch.randn(reps, n, k, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(reps, m, k, device="cuda", dtype=torch.bfloat16)
    dtype = torch.float if head else torch.bfloat16
    y = torch.empty(reps, m, n, device="cuda", dtype=dtype)
    ref = (
        torch.stack([a.float() @ b.float().T for a, b in zip(x, w)])
        if not head
        else torch.stack(
            [torch.mm(a, b.T, out_dtype=torch.float32) for a, b in zip(x, w)]
        )
    )
    tg = {}
    errors = {}
    tops = {}
    times = {}
    for warps in (0, 1, 2, 4, 8):

        def step(warps=warps):
            for i in range(reps):
                if not warps:
                    if head:
                        torch.mm(x[i], w[i].T, out_dtype=torch.float32, out=y[i])
                    else:
                        torch.mm(x[i], w[i].T, out=y[i])
                else:
                    rc = op(
                        x[i].data_ptr(),
                        w[i].data_ptr(),
                        y[i].data_ptr(),
                        m,
                        n,
                        k,
                        warps,
                        s.cuda_stream,
                    )
                    if rc:
                        raise RuntimeError(rc)

        step()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            step()
        g.replay()
        r = ref.to(dtype).float()
        errors[warps] = float((y.float() - r).norm() / r.norm())
        tops[warps] = int((y.argmax(-1) != ref.argmax(-1)).sum())
        if warps:
            assert errors[warps] < (1e-5 if head else 0.001)
        tg[warps] = g
        times[warps] = []
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(15):
        for wid in random.Random(i + 42).sample(list(tg), len(tg)):
            g = tg[wid]
            g.replay()
            a.record()
            for _ in range(3):
                g.replay()
            b.record()
            b.synchronize()
            times[wid].append(a.elapsed_time(b) * 1000 / (reps * 3))
    result = {i: round(st.median(vals[2:]), 3) for i, vals in times.items()}
    print(m, n, k, result, errors, tops if head else "", flush=True)
    return dict(m=m, n=n, k=k, us=result, rel=errors, top_diff=tops, times=times)


out = []
for m, n, k in [(1, 65536, 5632), (4, 65536, 5632)] + [
    (4, n, k)
    for n, k in [
        (7680, 5632),
        (2560, 5632),
        (1024, 5632),
        (136, 5632),
        (5632, 640),
        (5632, 1536),
        (5632, 1792),
        (5632, 2048),
        (1536, 5632),
        (1792, 5632),
    ]
]:
    out.append(bench(m, n, k))
    Path("probes.json").write_text(json.dumps(out))
