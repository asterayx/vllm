# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline consistency checks for the SM120 concurrency experiments."""

import json
import runpy
import statistics
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent
TUNE = ROOT / "tune/comm-opt-1"


def read(path):
    return json.loads(path.read_text())


REPORT = read(ROOT / "results/p1821/summary.json")
RUNS = REPORT["runs"]
BASE = RUNS["z17ref"]["metrics"]
ACTIVE = REPORT["selected"]


class ConcurrencyTests(unittest.TestCase):
    def test_profile(self):
        cfg = read(TUNE / f"{ACTIVE}.json")
        self.assertEqual(cfg, REPORT["profiles"][ACTIVE])
        args = read(ROOT / "launch.json")
        self.assertEqual(args.count("--enable-prompt-tokens-details"), 1)
        env = read(ROOT / "tune/runtime-env.json")
        prev = read(TUNE / "p17m.json")
        self.assertEqual(cfg["env"], prev["env"])
        for key, value in cfg["env"].items():
            self.assertEqual(env[key], value)
        for key, value in cfg["args"].items():
            self.assertEqual(args.count(key), 1)
            self.assertEqual(args[args.index(key) + 1], value)
        for key in (
            "--tensor-parallel-size",
            "--pipeline-parallel-size",
            "--speculative-config",
        ):
            self.assertEqual(cfg["args"][key], prev["args"][key])
        self.assertEqual(cfg["args"]["--gpu-memory-utilization"], ".68")
        old = REPORT["profiles"]["z20dyn"]
        self.assertEqual(old["args"]["--gpu-memory-utilization"], ".66")
        self.assertEqual(
            {**old["args"], "--gpu-memory-utilization": ".68"}, cfg["args"]
        )
        self.assertEqual(
            cfg["args"]["--scheduler-cls"], "long_mix.AdaptiveLongMixScheduler"
        )
        seqs = int(cfg["args"]["--max-num-seqs"])
        self.assertEqual(seqs, 16)
        spec = json.loads(cfg["args"]["--speculative-config"])
        self.assertEqual(spec, {"method": "mtp", "num_speculative_tokens": 3})
        graph = json.loads(cfg["args"]["--compilation-config"])
        self.assertEqual(graph["cudagraph_mode"], "FULL_DECODE_ONLY")
        self.assertTrue(
            set(range(4, seqs * 4 + 1, 4)) <= set(graph["cudagraph_capture_sizes"])
        )
        self.assertEqual(int(cfg["args"]["--max-num-batched-tokens"]), 2048 + seqs * 4)
        self.assertEqual(args[args.index("--max-model-len") + 1], "1048576")

    def test_counters(self):
        for label, data in RUNS.items():
            h = data["health"]
            self.assertEqual(h["pids"], 1)
            self.assertEqual(h["preemptions"], 0)
            self.assertGreater(h["free_mib"], 0)
            if label in REPORT["profiles"]:
                self.assertEqual(h["errors"], 0)
                self.assertTrue(h["active16"])
            for name, row in data["metrics"].items():
                with self.subTest(label=label, name=name):
                    if name == "short":
                        self.assertEqual(len(row["samples"]), 18)
                        self.assertAlmostEqual(
                            statistics.median(row["samples"]), row["tps"], delta=0.0001
                        )
                        continue
                    case = name.removeprefix("warm").removeprefix("shared")
                    n = int(case.split("x")[-1])
                    self.assertEqual(len(row["ttfts"]), n)
                    self.assertEqual(len(row["tps"]), n)
                    self.assertAlmostEqual(
                        statistics.median(row["ttfts"]), row["tt"], delta=0.0001
                    )
                    self.assertAlmostEqual(
                        statistics.median(row["tps"]), row["dec"], delta=0.0001
                    )
                    self.assertAlmostEqual(
                        max(row["ttfts"]), row["worst"], delta=0.0001
                    )
                    self.assertEqual(row["preemptions"], 0)
                    self.assertEqual(
                        row["output"], n * (1024 if name.startswith("warm") else 256)
                    )
                    if name.startswith(("warm", "shared")):
                        self.assertGreater(row["cached"], 0)
                    else:
                        self.assertEqual(row["cached"], 0)
                    if name in BASE:
                        self.assertEqual(row["input"], BASE[name]["input"])
                        self.assertEqual(row["cached"], BASE[name]["cached"])

    def test_sixteen_active(self):
        selected = RUNS[ACTIVE]["metrics"]
        for name in ("8x16", "warm8x16", "shared16"):
            prev = BASE[name]
            row = selected[name]
            self.assertLessEqual(prev["peak"], 8)
            self.assertEqual(row["peak"], 16)
            self.assertGreater(row["out"], prev["out"])
            self.assertLess(row["worst"], prev["worst"])
        self.assertEqual(selected["128x16"]["output"], 4096)
        self.assertEqual(selected["128x8"]["input"], 1047863)
        warm = selected["warm128x16"]
        previous = RUNS["z20dyn"]["metrics"]["warm128x16"]
        self.assertEqual(warm["peak"], 16)
        self.assertEqual(previous["input"], warm["input"])
        self.assertGreater(warm["cached"], previous["cached"])
        self.assertGreater(warm["out"], previous["out"])
        self.assertLess(warm["worst"], previous["worst"])
        self.assertGreater(
            RUNS[ACTIVE]["health"]["capacity"], RUNS["z20dyn"]["health"]["capacity"]
        )

    def test_window_boundaries(self):
        # Load the deployment plugin without importing Torch or allocating GPUs.
        class FakeScheduler:
            def schedule(self, throttle_prefills=False):
                if throttle_prefills:
                    assert not self.prefill_capacity_bound
                return throttle_prefills

        modules = {
            "vllm.logger": SimpleNamespace(init_logger=Mock()),
            "vllm.v1.core.sched.async_scheduler": SimpleNamespace(
                AsyncScheduler=FakeScheduler
            ),
        }
        with patch.dict(sys.modules, modules):
            scheduler = runpy.run_path(str(TUNE.parent / "long_mix.py"))[
                "AdaptiveLongMixScheduler"
            ]()
        for n in (1, 8, 9, 16):
            scheduler.get_request_counts = Mock(return_value=(1, n - 1))
            for k in (0, 1, 2, 3, 4):
                self.assertIsNone(scheduler._cadence(24575, k))
                expected = (16, 4) if k >= 4 and n > 8 else None
                self.assertEqual(scheduler._cadence(24576, k), expected)
                self.assertEqual(scheduler._cadence(65535, k), expected)
                expected = None
                if k:
                    expected = (8, 4) if n <= 8 else (12, 8 if k >= 2 else 4)
                self.assertEqual(scheduler._cadence(65536, k), expected)

        scheduler.prefill_capacity_bound = True
        scheduler._window = Mock(return_value=(12, 8))
        self.assertEqual(
            [scheduler.schedule() for _ in range(21)],
            [False] * 12 + [True] * 8 + [False],
        )
        self.assertTrue(scheduler.prefill_capacity_bound)
        scheduler._window.return_value = None
        self.assertFalse(scheduler.schedule())
        self.assertEqual((scheduler.mixed, scheduler.remaining), (0, 0))

    def test_validation(self):
        v = REPORT["validation"]
        self.assertEqual(len(v["sixteen"]), 16)
        self.assertTrue(all(x["ok"] for x in v["sixteen"]))
        self.assertEqual(v["quality"], 12)
        self.assertEqual(v["retrieval"], [[n * 1024, 3] for n in (8, 32, 128, 256)])
        self.assertEqual(len(v["mixed"]), 2)
        self.assertTrue(all(x["ok"] for x in v["mixed"]))
        self.assertEqual(v["restarts"], 0)
        self.assertTrue(v["gateway"] and v["compatibility"])


if __name__ == "__main__":
    unittest.main()
