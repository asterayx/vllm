# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes as c
import json
import statistics as st
from pathlib import Path

import torch

op = c.CDLL(str(Path("../p48/libtiny2.so").resolve())).compute
op.argtypes = [c.c_void_p] * 3 + [c.c_int] * 4 + [c.c_void_p] + [c.c_int] * 2
torch.manual_seed(78271)
s = torch.cuda.Stream()
torch.cuda.set_stream(s)


def run(m, n, k, router):
    # Rotate all weights so a layer cannot stay in L2 between replays.
    reps = min(64, max(5, 120000000 // (k * n)))
    w = torch.randn(
        reps, n, k, dtype=torch.float32 if router else torch.bfloat16, device="cuda"
    )
    x = torch.randn(reps, m, k, dtype=torch.bfloat16, device="cuda")
    y = torch.empty(reps, m, n, dtype=w.dtype, device="cuda")
    ref = torch.bmm(x.float(), w.transpose(1, 2).float()).to(w.dtype)
    tm = {}

    def test(nt, r):
        def step():
            for i in range(reps):
                if not nt:
                    torch.mm(x[i].to(w.dtype), w[i].T, out=y[i])
                else:
                    assert (
                        op(
                            x[i].data_ptr(),
                            w[i].data_ptr(),
                            y[i].data_ptr(),
                            m,
                            n,
                            k,
                            router,
                            s.cuda_stream,
                            nt,
                            r,
                        )
                        == 0
                    )

        step()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            step()
        g.replay()
        diff = (y.float() - ref.float()).abs()
        err = diff.norm() / ref.float().norm()
        if nt:
            assert err < (2e-5 if router else 0.001), (nt, r, err, diff.max())
        times = []
        p, q = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        for _i in range(9):
            p.record()
            for _ in range(3):
                g.replay()
            q.record()
            q.synchronize()
            times.append(p.elapsed_time(q) * 1000 / (reps * 3))
        tm[f"{nt}/{r}"] = [round(st.median(times), 3), float(err)]

    for nt, r in [
        (0, 0),
        (128, 4),
        (256, 4),
        (512, 4),
        (128, 2),
        (256, 2),
        (128, 1),
        (256, 1),
        (512, 1),
        (256, 5),
        (256, 6),
        (512, 5),
        (512, 6),
    ]:
        if r and m % r:
            continue
        test(nt, r)
    best = min(tm, key=lambda x: tm[x][0])
    print(m, n, k, round(tm["0/0"][0], 2), best, tm[best], flush=True)
    return dict(m=m, n=n, k=k, router=router, results=tm, best=best)


out = []
for m in (4,):
    for n, k in [
        (7680, 5632),
        (2560, 5632),
        (1024, 5632),
        (136, 5632),
        (5632, 1536),
        (5632, 1792),
    ]:
        out.append(run(m, n, k, n == 512))
        Path("reuse.json").write_text(json.dumps(out, indent=2))
