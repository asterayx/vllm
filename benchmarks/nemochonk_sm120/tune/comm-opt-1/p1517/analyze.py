# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collect numerical metrics only from P15-P17 trace runs."""

import json
import statistics
import sys
from pathlib import Path


def trace(path):
    data = json.loads(path.read_text())
    recorded = data["summary"]
    rows = sorted(data["rows"], key=lambda x: x["start"] + x["tt"])
    counters = recorded["dt"]
    n = len(rows)
    assert n in (1, 8)
    # The last usage-only frame may follow the final visible text.
    # trial.py checks final usage and DONE per request before saving.
    assert all(r["points"] and 0 < r["points"][-1][1] <= 256 for r in rows)
    assert counters["generation_tokens_total"] == 256 * n
    assert counters["num_preemptions_total"] == 0
    if not path.stem.startswith("warm"):
        assert counters["prefix_cache_hits_total"] == 0
    assert counters["prompt_tokens_total"] == sum(r["inp"] for r in rows)
    last = rows[-1]["start"] + rows[-1]["tt"]
    gaps = [
        1000 * (right[0] - left[0])
        for r in rows
        for left, right in zip(r["points"], r["points"][1:])
        if r["start"] + right[0] < last
    ]
    return {
        "tt": round(recorded["tt"], 5),
        "worst": round(max(x["tt"] for x in rows), 5),
        "out": round(recorded["out"], 5),
        "dec": round(recorded["dec"], 5),
        "first_five": round(statistics.median(x["dec"] for x in rows[:5]), 5),
        "gaps": len(gaps),
        "gap_ms": round(statistics.median(gaps), 3) if gaps else None,
        "mean_gap_ms": round(statistics.mean(gaps), 3) if gaps else None,
        "fast_intervals_pct": round(100 * sum(g < 100 for g in gaps) / len(gaps), 3)
        if gaps
        else None,
        "tps": [round(r["dec"], 4) for r in rows],
        "ttft": [round(r["tt"], 5) for r in rows],
        "order": [r["i"] for r in rows],
        "input_tokens": [r["inp"] for r in sorted(rows, key=lambda x: x["i"])],
        "counters": counters,
    }


def short(path):
    data = json.loads(path.read_text())
    assert len(data) == 18 and all(r["tokens"] == 192 for r in data)
    return {
        "n": len(data),
        "tps": round(statistics.median(r["decode_tps"] for r in data), 5),
        "aggregate": round(
            191 * len(data) / sum(r["seconds"] - r["ttft_seconds"] for r in data), 5
        ),
        "ms": round(statistics.median(r["ms"] for r in data), 5),
        "accepted": round(statistics.median(r["accepted_per_step"] for r in data), 5),
        "samples": [round(r["decode_tps"], 5) for r in data],
    }


if __name__ == "__main__":
    for name in sys.argv[1:]:
        path = Path(name)
        print(
            name, json.dumps(short(path) if path.name == "steady.json" else trace(path))
        )
