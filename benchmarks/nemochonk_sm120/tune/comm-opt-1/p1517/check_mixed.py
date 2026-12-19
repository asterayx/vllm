# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise exact marker retrieval while two independent 128K requests overlap."""

import concurrent.futures
import json
import sys
import threading
import urllib.request
import uuid
from pathlib import Path

MODEL = "nemochonk-flash-422b-a24b-preview"
URL = "http://127.0.0.1:18000"
ROOT = Path(__file__).resolve().parent


def check(job, barrier):
    msgs, codes, _ = job
    text = msgs[0]["content"].split("</log>")[0] + "</log>\n"
    text += (
        "Return only a JSON object containing the exact values of start_code, "
        "middle_code, end_code found in the AUDIT CHECKPOINT records. "
        "Do not summarize the log."
    )
    data = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 1536,
        "temperature": 0,
        "seed": 42,
        "reasoning_effort": "low",
        "cache_salt": uuid.uuid4().hex,
    }
    request = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    barrier.wait(timeout=10)
    with urllib.request.urlopen(request, timeout=240) as response:
        result = json.load(response)
    answer = result["choices"][0]["message"]["content"].strip()
    if answer.startswith("```"):
        answer = answer.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return {
        "tokens": result["usage"]["prompt_tokens"],
        "output": result["usage"]["completion_tokens"],
        "ok": json.loads(answer) == codes,
    }


def main(run):
    if not run.replace("_", "").isalnum():
        raise SystemExit("Invalid label")
    out = ROOT / (run + ".retrieval.json")
    assert not out.exists()
    with urllib.request.urlopen(URL + "/metrics", timeout=5) as response:
        counters = [
            float(line.split()[1])
            for line in response.read().decode().splitlines()
            if line.startswith(
                ("vllm:num_requests_running{", "vllm:num_requests_waiting{")
            )
        ]
    assert len(counters) == 2 and not any(counters)
    jobs = json.loads((ROOT.parent / "p914/128x8_a.prompts").read_text())[:2]
    gate = threading.Barrier(2)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(lambda job: check(job, gate), jobs))
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(rows)
    assert len(rows) == 2 and all(r["ok"] and r["tokens"] > 128000 for r in rows)


if __name__ == "__main__":
    main(sys.argv[1])
