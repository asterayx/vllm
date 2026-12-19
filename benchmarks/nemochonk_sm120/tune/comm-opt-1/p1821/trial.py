# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time independent, shared or warm streams and save only numeric traces."""

import concurrent.futures
import json
import statistics as st
import sys
import threading
import time
import urllib.request
from pathlib import Path

T = Path(__file__).resolve().parent.parent / "p914"

url = "http://127.0.0.1:18000"
model = "nemochonk-flash-422b-a24b-preview"
if len(sys.argv) != 4:
    raise SystemExit("Usage: trial.py LABEL 8x16 256")
run, case, tokens = sys.argv[1:]
tokens = int(tokens)
if not all(x.replace("_", "").isalnum() for x in (run, case)):
    raise SystemExit("Invalid label")
size, n = map(int, case.split("x"))
if case not in (
    "8x8",
    "8x16",
    "32x8",
    "32x16",
    "128x1",
    "128x8",
    "128x16",
) or tokens not in (32, 256, 1024, 2048):
    raise SystemExit("Unsupported batch or token count")
warm = run.startswith("warm")
shared = run.startswith(("prime", "shared"))
salt = "sm120-1821-" + run.removeprefix("warm").removeprefix("shared").removeprefix(
    "prime"
)


def inputs(count, part):
    return json.loads((T / f"{size}x{count}_{part}.prompts").read_text())


jobs = inputs(1 if n == 1 or shared else 8, "a")
if shared:
    jobs = [json.loads(json.dumps(jobs[0])) for _ in range(n)]
    if n > 1:
        for i, job in enumerate(jobs):
            job[0][-1]["content"] += (
                "\nRequest suffix " + str(i) + " for this shared audit log."
            )
elif n == 16:
    jobs += inputs(8, "b")
root = Path(__file__).parent
output = root / (run + ".json")
assert len(jobs) == n and not output.exists()


def metrics():
    with urllib.request.urlopen(url + "/metrics", timeout=8) as f:
        lines = f.read().decode().splitlines()
    keys = [
        "num_requests_running",
        "num_requests_waiting",
        "prefix_cache_hits_total",
        "prompt_tokens_total",
        "generation_tokens_total",
        "spec_decode_num_drafts_total",
        "spec_decode_num_accepted_tokens_total",
        "num_preemptions_total",
        "iteration_tokens_total_count",
    ]
    if any(not any(line.startswith("vllm:" + k + "{") for line in lines) for k in keys):
        raise RuntimeError("Incomplete vLLM metrics")
    return {
        k: sum(
            float(line.split()[1])
            for line in lines
            if line.startswith("vllm:" + k + "{")
        )
        for k in keys
    }


def req(i):
    body = {
        "model": model,
        "messages": jobs[i][0],
        "max_tokens": tokens,
        "min_tokens": tokens,
        "ignore_eos": True,
        "temperature": 0,
        "seed": 42,
        "reasoning_effort": "low",
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        "cache_salt": salt,
    }
    data = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    gate.wait(timeout=15)
    ts = time.perf_counter
    start = ts()
    points = []
    text = ""
    usage = {}
    done = False
    with urllib.request.urlopen(data, timeout=900) as f:
        for line in f:
            t = ts()
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            obj = json.loads(line[6:])
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices", []):
                d = choice["delta"]
                val = (d.get("reasoning") or d.get("reasoning_content") or "") + (
                    d.get("content") or ""
                )
                if val:
                    points.append(
                        (round(t - start, 5), usage.get("completion_tokens", 0))
                    )
                    text += val
    end = ts()
    assert done and usage["completion_tokens"] == tokens and points
    tt = points[0][0]
    dur = end - start - tt
    r = {
        "i": i,
        "start": start,
        "tt": tt,
        "sec": dur,
        "dec": (tokens - 1) / dur,
        "events": len(points),
        "inp": usage["prompt_tokens"],
        "hits": sum(k in text for k in jobs[i][1].values()),
        "generated": usage["completion_tokens"],
        "points": points,
    }
    print(
        i,
        "tt,dec_s,tps,events,check",
        round(tt, 3),
        round(dur, 3),
        round((tokens - 1) / dur, 3),
        len(points),
        r["hits"],
        flush=True,
    )
    return r


gate = threading.Barrier(n)
for _ in range(120):
    a = metrics()
    if not (a["num_requests_running"] or a["num_requests_waiting"]):
        break
    time.sleep(1)
else:
    raise RuntimeError("busy")

trace = []
with concurrent.futures.ThreadPoolExecutor(n) as pool:
    futures = [pool.submit(req, i) for i in range(n)]
    while not all(f.done() for f in futures):
        time.sleep(0.4)
        m = metrics()
        trace.append([time.perf_counter(), *[m[k] - a[k] for k in a]])
    rows = [f.result() for f in futures]
time.sleep(0.5)
b = metrics()
dt = {k: int(b[k] - a[k]) for k in b}
start = min(x["start"] for x in rows)
for x in rows:
    x["start"] -= start
for x in trace:
    x[0] -= start
summary = {
    "tt": st.median(x["tt"] for x in rows),
    "dec": st.median(x["dec"] for x in rows),
    "out": tokens * n / max(x["start"] + x["tt"] + x["sec"] for x in rows),
    "order": [x["i"] for x in sorted(rows, key=lambda x: x["tt"] + x["start"])],
    "dt": dt,
    "case": case,
    "generated": tokens,
    "run": run,
    "worst": max(x["tt"] for x in rows),
    "peak": max(x[1] for x in trace),
    "queue": max(x[2] for x in trace),
    "first": st.median(
        x["dec"] for x in sorted(rows, key=lambda x: x["tt"])[: min(n, 5)]
    ),
}
output.write_text(json.dumps({"summary": summary, "rows": rows, "trace": trace}))
print(
    time.strftime("%T"),
    run,
    *(
        round(summary[k], 3)
        for k in ("tt", "worst", "out", "dec", "first", "peak", "queue")
    ),
    dt["prefix_cache_hits_total"],
    dt["num_preemptions_total"],
    flush=True,
)
assert (
    dt["generation_tokens_total"] == tokens * n
    and not dt["num_preemptions_total"]
    and (warm or shared or not dt["prefix_cache_hits_total"])
    and dt["prompt_tokens_total"] == sum(x["inp"] for x in rows)
)
