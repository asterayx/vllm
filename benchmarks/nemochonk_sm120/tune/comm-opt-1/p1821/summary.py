# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read only numeric benchmark outputs from the scale-up runs."""

import json
import statistics as st
import sys
from pathlib import Path

P = Path(__file__).parent.resolve()
D = P.parent


def read(f):
    return json.loads(f.read_text())


def batch(f):
    data = read(f)
    s = data["summary"]
    c = s["dt"]
    rows = data["rows"]
    n = len(rows)
    assert n == int(s["case"].split("x")[-1])
    assert all(r["points"] and 0 < r["points"][-1][1] <= s["generated"] for r in rows)
    assert all(r["generated"] == s["generated"] for r in rows)
    assert c["generation_tokens_total"] == n * s["generated"]
    assert c["prompt_tokens_total"] == sum(r["inp"] for r in rows)
    assert not c["num_preemptions_total"]
    warm = f.name.startswith(("warm", "shared"))
    if not warm:
        assert not c["prefix_cache_hits_total"]
    return {
        k: round(s[k], 5)
        for k in ["tt", "worst", "out", "dec", "first", "peak", "queue"]
    } | {
        "input": c["prompt_tokens_total"],
        "output": c["generation_tokens_total"],
        "cached": c["prefix_cache_hits_total"],
        "drafts": c["spec_decode_num_drafts_total"],
        "accepted": c["spec_decode_num_accepted_tokens_total"],
        "preemptions": c["num_preemptions_total"],
        "ttfts": [round(x["tt"], 4) for x in rows],
        "tps": [round(x["dec"], 4) for x in rows],
    }


def short(f):
    data = read(f)
    if len(data) != 18:
        return {}
    assert all(r["tokens"] == 192 for r in data)
    return {
        "tps": round(st.median(r["decode_tps"] for r in data), 4),
        "ms": round(st.median(r["ms"] for r in data), 5),
        "aggregate": round(
            191 * len(data) / sum(r["seconds"] - r["ttft_seconds"] for r in data), 4
        ),
        "samples": [round(r["decode_tps"], 5) for r in data],
    }


def health(tag):
    mon = D / (tag + ".monitor")
    out = {}
    if mon.is_file():
        obs = [json.loads(x) for x in mon.read_text().splitlines()]
        if obs:
            out = {
                "samples": len(obs),
                "pids": len({x["pid"] for x in obs}),
                "free_mib": min(min(x["free"]) for x in obs),
                "max_kv_pct": round(
                    100 * max(x["kv_cache_usage_perc"] for x in obs), 3
                ),
                "preemptions": max(x["num_preemptions_total"] for x in obs),
            }
    return out


def collect(tag):
    base = {}
    s = D / tag / "steady.json"
    if s.is_file():
        base["short"] = short(s)
    for prefix in ("", "warm", "shared"):
        for path in sorted(P.glob(prefix + tag + "*.json")):
            case = prefix + path.stem[len(prefix + tag) :]
            if case.removeprefix(prefix) in (
                "128x1",
                "128x8",
                "128x16",
                "8x8",
                "8x16",
                "32x8",
                "32x16",
                "8",
                "16",
            ):
                base[case] = batch(path)
    return {"metrics": base, "health": health(tag)}


if __name__ == "__main__":
    for label in sys.argv[1:]:
        if not label.replace("_", "").isalnum():
            raise SystemExit("Invalid label")
        x = collect(label)
        print(label, x["health"])
        for k, v in x["metrics"].items():
            if k == "short":
                print(k, v.get("tps"), v.get("ms"))
                continue
            print(
                k,
                *(
                    round(v[p], 3)
                    for p in [
                        "tt",
                        "worst",
                        "out",
                        "dec",
                        "first",
                        "peak",
                        "queue",
                        "cached",
                    ]
                ),
            )
