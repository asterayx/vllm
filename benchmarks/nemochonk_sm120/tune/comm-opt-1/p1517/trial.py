# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time cold, fixed-order or warm streams and save only numeric traces."""

import concurrent.futures
import json
import statistics as st
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

T = Path(__file__).resolve().parent.parent / "p914"

url = "http://127.0.0.1:18000"
model = "nemochonk-flash-422b-a24b-preview"
if len(sys.argv) != 3:
    raise SystemExit("Usage: trial.py RUN CASE (for example simP15 128x8_a)")
run, case = sys.argv[1:3]
if not all(x.replace("_", "").isalnum() for x in (run, case)):
    raise SystemExit("Invalid label")
n = int(case.split("_")[0].split("x")[1])
assert n in (1, 8)
salt = uuid.uuid4().hex
gap = 0.14 if run.startswith("fixed") else 0.0
if run.startswith(("sim", "warm")):
    salt = "synthetic-lat1517-" + run[3 if run.startswith("sim") else 4 :]
prompt_file = T / (case + ".prompts")
if not prompt_file.exists():
    raise SystemExit("Generate matching synthetic inputs with p914/compare.py first")
jobs = json.loads(prompt_file.read_text())[:n]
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
        "max_tokens": 256,
        "min_tokens": 256,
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
    time.sleep(gap * (n - 1 - i if run.endswith("Rev") else i))
    ts = time.perf_counter
    start = ts()
    points = []
    text = ""
    usage = {}
    done = False
    with urllib.request.urlopen(data, timeout=480) as f:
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
    assert done and usage["completion_tokens"] == 256 and points
    tt = points[0][0]
    dur = end - start - tt
    r = {
        "i": i,
        "start": start,
        "tt": tt,
        "sec": dur,
        "dec": 255 / dur,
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
        round(255 / dur, 3),
        len(points),
        r["hits"],
        flush=True,
    )
    return r


gate = threading.Barrier(n)
a = metrics()
assert not (a["num_requests_running"] or a["num_requests_waiting"])
trace = []
with concurrent.futures.ThreadPoolExecutor(n) as pool:
    futures = [pool.submit(req, i) for i in range(n)]
    while not all(f.done() for f in futures):
        time.sleep(1)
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
    "out": 256 * n / max(x["start"] + x["tt"] + x["sec"] for x in rows),
    "order": [x["i"] for x in sorted(rows, key=lambda x: x["tt"] + x["start"])],
    "dt": dt,
}
output.write_text(json.dumps({"summary": summary, "rows": rows, "trace": trace}))
print(summary, flush=True)
assert (
    dt["generation_tokens_total"] == 256 * n
    and not dt["num_preemptions_total"]
    and (run.startswith("warm") or not dt["prefix_cache_hits_total"])
    and dt["prompt_tokens_total"] == sum(x["inp"] for x in rows)
)
