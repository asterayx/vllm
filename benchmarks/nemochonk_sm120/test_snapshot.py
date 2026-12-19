# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Offline checks for the xzss configuration and archived measurements."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


class SnapshotTests(unittest.TestCase):
    def test_launch_matches_profile(self):
        profile = read("tune/comm-opt-1/rapid.json")
        args = read("launch.json")
        env = read("tune/runtime-env.json")
        archived = read("results/p1517/launch.json")
        for name, value in profile["args"].items():
            self.assertEqual(archived[archived.index(name) + 1], value)
            # P21 reserves additional KV space for 16 long sessions.
            if name == "--gpu-memory-utilization":
                self.assertEqual(value, ".66")
                self.assertEqual(args[args.index(name) + 1], ".68")
            else:
                self.assertEqual(args[args.index(name) + 1], value)
        for name, value in profile["env"].items():
            self.assertEqual(env[name], value)
        self.assertEqual(profile, read("results/p48/summary.json")["profile"])
        self.assertEqual(profile["args"]["--tensor-parallel-size"], "4")
        self.assertEqual(profile["args"]["--pipeline-parallel-size"], "2")
        spec = json.loads(profile["args"]["--speculative-config"])
        self.assertEqual(
            spec["num_speculative_tokens"] + 1, int(env["NEMO_DECODE_ROWS"])
        )
        graph = json.loads(args[args.index("--compilation-config") + 1])
        self.assertIn(int(env["NEMO_DECODE_ROWS"]), graph["cudagraph_capture_sizes"])

    def test_profile_coverage(self):
        devices = read("results/p48/profile.json")["devices"]
        self.assertEqual({gpu for gpu, count in devices if count > 0}, set(range(8)))
        shapes = read("results/p48/summary.json")["active_shapes"]
        self.assertCountEqual(shapes, [["4", str(n)] for n in (40, 512, 1536, 1792)])

    def test_concurrent_requests(self):
        report = read("results/rapidiso/report.json")
        for case in ("8x8", "32x8", "128x8"):
            with self.subTest(case=case):
                rows = report[case]["requests"]
                self.assertEqual(len(rows), 8)
                self.assertTrue(all(r["dec"] > 0 and r["tt"] > 0 for r in rows))
        self.assertEqual(report["quality"]["passed"], 12)

    def test_retrieval_and_stability(self):
        checks = read("results/rapidiso/verification.json")
        self.assertEqual(checks["errors"], 0)
        self.assertEqual(checks["preemptions"], 0)
        self.assertEqual(
            {r["size"]: r["correct"] for r in checks["retrieval"]},
            {8192: 3, 32768: 3, 131072: 3, 262144: 3},
        )
        quiet = read("results/rapidiso/quiet.json")
        self.assertTrue(quiet and all(r["ok"] for r in quiet))


if __name__ == "__main__":
    unittest.main()
