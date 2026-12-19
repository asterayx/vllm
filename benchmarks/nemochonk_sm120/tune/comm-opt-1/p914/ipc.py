# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import datetime
import json
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist
from flashinfer.comm import PcieIpcAllReduceWorkspace

rank = int(os.environ["LOCAL_RANK"])
torch.accelerator.set_device_index(rank)
dist.init_process_group(
    "nccl", device_id=torch.device("cuda", rank), timeout=datetime.timedelta(seconds=75)
)
group = dist.group.WORLD
assert dist.get_world_size() == 4
hidden = 5632
dtype = torch.bfloat16
sizes = (1, 4, 8, 16, 32)
devs = os.environ["CUDA_VISIBLE_DEVICES"].replace(",", "")
s = torch.cuda.Stream()
torch.cuda.set_stream(s)
ws = PcieIpcAllReduceWorkspace(
    group=group,
    max_numel=hidden * 32,
    dtype=dtype,
    tune_batches=sizes,
    tune_cache=str(Path("ipc" + devs + "_cache.json").resolve()),
)
tune_group = dist.new_group(backend="gloo")
torch.accelerator.synchronize()
ws.rebind_stream()
ws.tune([hidden], dtype=dtype, tune_group=tune_group)
ws.prepare([(m, hidden) for m in sizes], dtype=dtype)
torch.accelerator.synchronize()
ws.rebind_stream()
out = {}
for m in sizes:
    x = torch.full((m, hidden), rank + 1, dtype=dtype, device="cuda")
    assert ws.supports(x)
    times = {}
    for backend in ("nccl", "ipc", "nccl2"):
        static = torch.zeros_like(x)

        def op(backend=backend, x=x, static=static):
            if backend == "ipc":
                return ws.all_reduce(x)
            dist.all_reduce(static)
            return static

        static.copy_(x)
        y = op()
        assert (y == 10).all().item()
        static.zero_()
        for _i in range(8):
            op()
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _i in range(16):
                res = op()
        g.replay()
        if backend == "ipc":
            assert (res == 10).all().item()
        vals = []
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        for _i in range(12):
            dist.barrier()
            s.synchronize()
            a.record()
            for _j in range(8):
                g.replay()
            b.record()
            b.synchronize()
            ms = torch.tensor([a.elapsed_time(b)], device="cuda")
            dist.all_reduce(ms, op=dist.ReduceOp.MAX)
            vals.append(ms.item() * 1000 / 128)
        times[backend] = round(statistics.median(vals[2:]), 3)
        del g
    out[m] = times
    if rank == 0:
        print(devs, m, times, flush=True)
if rank == 0:
    Path("ipc" + devs + ".json").write_text(json.dumps(out))
s.synchronize()
dist.barrier()
ws.destroy()
dist.destroy_process_group()
