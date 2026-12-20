"""Check the 22 model metrics against their instant cards without a live server."""

import json
import unittest
from collections import Counter
from pathlib import Path

import build


class TestModelHistory(unittest.TestCase):
    def test_layout(self):
        saved = json.loads(Path(build.__file__).with_name("dashboard.json").read_text())
        self.assertEqual(saved, build.d)
        cells = set()
        ids = set()
        for p in saved["panels"]:
            self.assertNotIn(p["id"], ids)
            ids.add(p["id"])
            g = p["gridPos"]
            for y in range(g["y"], g["y"] + g["h"]):
                for x in range(g["x"], g["x"] + g["w"]):
                    self.assertTrue(0 <= x < 24)
                    self.assertNotIn((x, y), cells)
                    cells.add((x, y))
        self.assertEqual(ids, set(range(1, 37)))

    def test_gateway_metrics(self):
        panels = {p["id"]: p for p in build.d["panels"]}
        for n, stage in enumerate(["first", "retry", "final", None], start=33):
            targets = panels[n]["targets"]
            self.assertEqual(len(targets), 5)
            for t in targets:
                self.assertTrue(t["range"] and not t["instant"])
                self.assertIn('job="xz-gateway"', t["expr"])
                if stage:
                    self.assertIn(f'stage="{stage}"', t["expr"])
                else:
                    self.assertIn("xz_gateway_business_5xx_total", t["expr"])

    def test_card_coverage(self):
        panels = {p["id"]: p for p in build.d["panels"]}
        expected = []
        actual = []
        for i in range(4):
            card, graph = panels[7 + i], panels[25 + i]
            self.assertEqual(card["gridPos"]["x"], graph["gridPos"]["x"])
            for item in card["targets"]:
                self.assertTrue(item["instant"] and not item["range"])
                expected.append(item["expr"])
        self.assertEqual(len(expected), 22)
        for n in range(25, 33):
            panel = panels[n]
            self.assertFalse(panel["fieldConfig"]["defaults"]["custom"]["spanNulls"])
            for item in panel["targets"]:
                self.assertTrue(item["range"] and not item["instant"])
                expr = item["expr"]
                if n == 32:
                    self.assertTrue(expr.startswith("avg_over_time("))
                    expr = expr.removeprefix("avg_over_time(").removesuffix("[$__interval])")
                elif n >= 29:
                    self.assertTrue(expr.startswith("max_over_time(("))
                    expr = expr.removeprefix("max_over_time((").removesuffix(")[$__interval:5s])")
                actual.append(expr)
        self.assertEqual(Counter(expected), Counter(actual))


if __name__ == "__main__":
    unittest.main()
