# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline validation of matched SM120 runs and the selected profile."""

import json
import statistics
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TUNE = ROOT / "tune/comm-opt-1"
REPORT = json.loads((ROOT / "results/p1517/summary.json").read_text())
METRICS = REPORT["metrics"]


class MixedLoadTests(unittest.TestCase):
    def test_p17_archive(self):
        active = REPORT["selected"]
        cfg = json.loads((TUNE / f"{active}.json").read_text())
        self.assertEqual(cfg, REPORT["profiles"][active])
        args = json.loads((ROOT / "results/p1517/launch.json").read_text())
        for option, value in cfg["args"].items():
            self.assertEqual(args[args.index(option) + 1], value)
        previous = json.loads((TUNE / "r914extended.json").read_text())
        self.assertEqual(previous["env"], cfg["env"])
        for name in (
            "--speculative-config",
            "--tensor-parallel-size",
            "--pipeline-parallel-size",
        ):
            self.assertEqual(cfg["args"][name], previous["args"][name])
        self.assertEqual(
            cfg["args"]["--scheduler-cls"], "long_mix.FrequentLongMixScheduler"
        )
        self.assertEqual(cfg["args"]["--max-num-batched-tokens"], "2080")

    def test_traces(self):
        for label in ("p14", "p15m", "p16m", "p17m"):
            data = METRICS[label]
            self.assertEqual(data["short"]["n"], 18)
            for case in ("128x1_a", "8x8_a", "32x8_a", "128x8_a"):
                self.assertEqual(
                    data[case]["input_tokens"], METRICS["p14"][case]["input_tokens"]
                )
            for name, row in data.items():
                if name.startswith("short"):
                    self.assertEqual(len(row["samples"]), 18)
                    continue
                with self.subTest(profile=label, case=name):
                    n = len(row["tps"])
                    counters = row["counters"]
                    self.assertEqual(sorted(row["order"]), list(range(n)))
                    self.assertEqual(counters["generation_tokens_total"], n * 256)
                    self.assertEqual(counters["num_preemptions_total"], 0)
                    self.assertEqual(counters["prefix_cache_hits_total"], 0)
                    self.assertAlmostEqual(
                        statistics.median(row["tps"]), row["dec"], delta=0.0001
                    )
                    self.assertAlmostEqual(
                        statistics.median(row["ttft"]), row["tt"], delta=0.0001
                    )

    def test_matched_long_runs(self):
        base = METRICS["p14"]
        trial = METRICS[REPORT["selected"]]
        for name in ("128x8_a", "128x8_repeat", "fixed128x8_a"):
            self.assertEqual(base[name]["input_tokens"], trial[name]["input_tokens"])
            if name.startswith("fixed"):
                self.assertEqual(base[name]["order"], trial[name]["order"])
            self.assertLess(trial[name]["tt"], base[name]["tt"])
            self.assertLess(trial[name]["worst"], base[name]["worst"])
            for key in ("out", "dec", "first_five"):
                self.assertGreater(trial[name][key], base[name][key])

    def test_health(self):
        health = REPORT["health"]
        for label in ("p15m", "p16m", "p17m"):
            self.assertEqual(health[label]["preemptions"], 0)
            self.assertEqual(health[label]["errors"], 0)
            self.assertEqual(health[label]["pids"], 1)
        v = health["final"]
        self.assertEqual(v["quality"], 12)
        self.assertEqual(v["retrieval"], [[n * 1024, 3] for n in (8, 32, 128, 256)])
        self.assertEqual(len(v["mixed"]), 2)
        self.assertTrue(all(x["ok"] for x in v["mixed"]))
        self.assertEqual(v["restarts"], 0)


if __name__ == "__main__":
    unittest.main()
