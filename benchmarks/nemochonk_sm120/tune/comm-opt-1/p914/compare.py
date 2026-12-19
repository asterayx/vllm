# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import concurrent.futures as cf
import hashlib
import json
import statistics as st
import subprocess
import sys
import threading
import time
import urllib.request as u
from pathlib import Path

T = Path(__file__).resolve().parent
D = T.parent
B = D.parents[1]
sys.path[:0] = [str(B / "loadtest"), str(B / "tune")]
from dataset import URL, make_prompt  # noqa: E402
from workload import generate  # noqa: E402

if len(sys.argv) < 3 or any(
    not value.replace("_", "").isalnum() for value in sys.argv[1:]
):
    raise SystemExit("Expected a run label and cases such as short1 8x8_a 32x1_a")
label = sys.argv[1]
f = T / label
f.mkdir(exist_ok=True)


def metrics():
    text = u.urlopen(URL + "/metrics", timeout=4).read().decode()
    return {
        k: sum(
            float(line.split()[1])
            for line in text.splitlines()
            if line.startswith("vllm:" + k + "{")
        )
        for k in [
            "num_requests_running",
            "num_requests_waiting",
            "generation_tokens_total",
            "prefix_cache_hits_total",
            "num_preemptions_total",
            "prompt_tokens_total",
            "spec_decode_num_drafts_total",
            "spec_decode_num_accepted_tokens_total",
        ]
    }


def idle():
    for _ in range(120):
        a = metrics()
        if a["num_requests_running"] == a["num_requests_waiting"] == 0:
            return a
        time.sleep(1)
    raise RuntimeError("busy")


def record(row):
    print(time.strftime("%T"), label, row, flush=True)
    with (f / "samples.jsonl").open("a") as fp:
        fp.write(json.dumps(row) + "\n")


def run(case):
    path = T / (case + ".prompts")
    size, n = map(int, case.split("_")[0].split("x"))
    if not path.exists():
        path.write_text(json.dumps([make_prompt(size * 1024) for i in range(n)]))
    jobs = json.loads(path.read_text())
    pre = idle()
    barrier = threading.Barrier(n, timeout=10)
    with cf.ThreadPoolExecutor(n) as pool:
        rows = list(pool.map(lambda x: generate(x, barrier), jobs))
    assert all(r["ok"] and r["first_clock"] for r in rows), [
        r.get("error") for r in rows
    ]
    time.sleep(0.5)
    post = metrics()
    delta = {k: int(post[k] - v) for k, v in pre.items()}
    tt = [round(r["ttft_s"], 4) for r in rows]
    wall = max(r["end_clock"] for r in rows) - min(r["start_clock"] for r in rows)
    record(
        dict(
            case=case,
            tt=st.median(tt),
            worst=max(tt),
            dec=round(st.median(r["decode_tps"] for r in rows), 3),
            out=round(n * 256 / wall, 3),
            cached=delta["prefix_cache_hits_total"],
            generated=delta["generation_tokens_total"],
            preempt=delta["num_preemptions_total"],
            codes=sum(r["codes_in_all_output"] for r in rows),
            tokens=sum(r["input_tokens"] for r in rows),
            times=tt,
        )
    )


def short(case):
    tag = "p914_" + label + case
    pre = idle()
    with (f / (case + ".log")).open("w") as fp:
        subprocess.run(
            [sys.executable, str(B / "perf/benchmark.py"), tag], stdout=fp, check=True
        )
    rows = json.loads((B / "perf" / (tag + "-benchmark.json")).read_text())["samples"]
    post = metrics()
    record(
        dict(
            case=case,
            dec=round(st.median(r["decode_tps"] for r in rows), 3),
            tps=[round(r["decode_tps"], 2) for r in rows],
            busy=[r["background_before"]["num_requests_running"] for r in rows],
            drafts=int(
                post["spec_decode_num_drafts_total"]
                - pre["spec_decode_num_drafts_total"]
            ),
            hashes=[
                hashlib.sha256(r["output"].encode()).hexdigest()[:10] for r in rows
            ],
        )
    )


for case in sys.argv[2:]:
    idle()
    if case.startswith("short"):
        short(case)
    else:
        run(case)
