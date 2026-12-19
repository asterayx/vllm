# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check exact JSON marker retrieval across 16 independent synthetic requests."""

import concurrent.futures
import json
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "p1517"))
from check_mixed import URL, check  # noqa: E402


def main(run):
    if not run.replace("_", "").isalnum():
        raise SystemExit("Invalid label")
    out = ROOT / (run + ".retrieval.json")
    if out.exists():
        raise FileExistsError(out)
    with urllib.request.urlopen(URL + "/metrics", timeout=5) as response:
        counters = [
            float(line.split()[1])
            for line in response.read().decode().splitlines()
            if line.startswith(
                ("vllm:num_requests_running{", "vllm:num_requests_waiting{")
            )
        ]
    assert len(counters) == 2 and not any(counters)
    jobs = []
    for part in ("a", "b"):
        jobs.extend(json.loads((ROOT.parent / f"p914/8x8_{part}.prompts").read_text()))
    assert len(jobs) == 16
    gate = threading.Barrier(len(jobs))
    with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
        rows = list(pool.map(lambda job: check(job, gate), jobs))
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(sum(r["ok"] for r in rows), len(rows))
    assert all(r["ok"] and r["tokens"] > 7800 for r in rows)


if __name__ == "__main__":
    main(sys.argv[1])
