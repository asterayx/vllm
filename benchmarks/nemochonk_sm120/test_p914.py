# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline SM120 comparison, deployment and rollback checks."""

import json
import runpy
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
TUNE = ROOT / "tune/comm-opt-1"
RESULTS = json.loads((ROOT / "results/p914/summary.json").read_text())


class ProjectionTests(unittest.TestCase):
    def test_profile(self):
        old = json.loads((TUNE / "rapid.json").read_text())
        old["env"]["NEMO_EXTENDED_GEMV"] = "1"
        profile = json.loads((TUNE / "r914extended.json").read_text())
        self.assertEqual(old, profile)
        self.assertEqual(profile, RESULTS["profile"])
        env = json.loads((ROOT / "tune/runtime-env.json").read_text())
        for key, value in profile["env"].items():
            self.assertEqual(env[key], value)
        shapes = {(int(n), int(k)) for n, k in RESULTS["shapes"]}
        expected = {(n, 5632) for n in (40, 136, 512, 1024, 1536, 1792, 2560, 7680)}
        self.assertEqual(shapes, expected | {(5632, 1536), (5632, 1792)})

    def test_matched_inputs(self):
        for key in ("base", "extended"):
            steady = RESULTS[key]["steady"]
            self.assertEqual(len(steady), 18)
            self.assertTrue(all(r["tokens"] == 192 for r in steady))
            median = statistics.median(r["decode_tps"] for r in steady)
            self.assertAlmostEqual(
                median, RESULTS[key]["summary"]["all"]["decode_tps"], 4
            )
        inputs = {}
        for key in ("base", "extended", "small", "repeat"):
            inputs[key] = {}
            for row in RESULTS[key]["samples"]:
                if "times" not in row:
                    continue
                case = row["case"]
                count = int(case.split("_")[0].split("x")[1])
                self.assertEqual(len(row["times"]), count)
                self.assertEqual(row["generated"], 256 * count)
                self.assertEqual(row["cached"], 0)
                self.assertEqual(row["preempt"], 0)
                inputs[key][case] = row["tokens"]
        self.assertEqual(inputs["base"], inputs["extended"])
        self.assertEqual(set(inputs["base"]), set(RESULTS["prompt_sha256"]))
        self.assertEqual(inputs["base"]["128x8_a"], 1047863)

    def test_validation(self):
        v = RESULTS["verification"]
        self.assertEqual(v["quality"], 12)
        self.assertEqual(v["retrieval"], [[n * 1024, 3] for n in (8, 32, 128, 256)])
        self.assertEqual((v["errors"], v["preemptions"], v["restarts"]), (0, 0, 0))
        self.assertEqual(v["pids"], 1)
        self.assertEqual(len(v["gateway"]), 6)
        self.assertEqual(len(v["compatibility"]), 6)

    def test_microbenchmarks(self):
        micro = RESULTS["micro"]
        self.assertEqual({x["m"] for x in micro["p10"]}, {1, 4})
        for row in micro["p10"]:
            self.assertFalse(any(row["top_diff"].values()))
        self.assertEqual(len(micro["p11"]), 6)
        for row in micro["p11"]:
            self.assertLess(row["result"][0], row["reference"])
            self.assertLess(row["result"][1], 0.001)
        self.assertEqual(len(micro["p12"]), 6)
        for row in micro["p12"]:
            self.assertEqual(len(row["us"]), 4)
            self.assertLess(max(row["err"].values()), 0.003)
        for group in ("0123", "4567"):
            timing = micro["p13"][group]["4"]
            self.assertLess(max(timing["nccl"], timing["nccl2"]), timing["ipc"])

    def test_busy_warmup(self):
        warmup = runpy.run_path(str(TUNE / "p914/warmup.py"))["warmup"]
        for metrics in (
            b"",
            b"vllm:num_requests_running{} 1\nvllm:num_requests_waiting{} 0",
            b"vllm:num_requests_running{} 0\nvllm:num_requests_waiting{} 1",
        ):
            with patch("urllib.request.urlopen") as request:
                request.return_value.__enter__.return_value.read.return_value = metrics
                warmup()
                request.assert_called_once()
                self.assertTrue(request.call_args.args[0].endswith("/metrics"))

    def test_switch(self):
        switch = runpy.run_path(str(TUNE / "switch.py"))["switch"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key, name in (
                ("long", "z21kv"),
                ("p17", "p17m"),
                ("p14", "r914extended"),
                ("rapid", "rapid"),
            ):
                profile = (TUNE / (name + ".json")).read_text()
                (root / (name + ".json")).write_text(profile)
                with (
                    patch.object(Path, "is_file", return_value=True),
                    patch("subprocess.run") as run,
                ):
                    run.return_value.returncode = 0
                    self.assertEqual(switch(key, root), 0)
                first = run.call_args_list[0].args[0]
                self.assertEqual(first[1], "apply.py")
                self.assertEqual(
                    json.loads((root / (first[2] + ".json")).read_text()),
                    json.loads(profile),
                )
                self.assertEqual(
                    run.call_count, 2 if key in ("long", "p17", "p14") else 1
                )
                if key in ("long", "p17", "p14"):
                    self.assertEqual(run.call_args.args[0][1], "p914/warmup.py")


if __name__ == "__main__":
    unittest.main()
