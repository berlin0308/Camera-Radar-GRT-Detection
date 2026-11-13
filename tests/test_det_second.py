"""det-v1 Amendment 1 (second rater): batch plan, gold gate, routing, kappa. Synthetic data only."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from detect import gt_build as B  # noqa: E402
from detect import gt_second as G  # noqa: E402


def pool(n_ped=58, n_non=34):
    return {**{f"p{i:03d}": "pedestrian" for i in range(n_ped)}, **{f"n{i:03d}": ("other" if i % 2 else "vehicle") for i in range(n_non)}}


class Plan(unittest.TestCase):
    def setUp(self):
        self.items = [f"{i:06x}" for i in range(2659)]
        self.plan = G.make_plan(self.items, pool(), 59, 450, 10, 5, set(self.items))

    def test_sizes_and_gold(self):
        bs = self.plan["batches"]
        self.assertEqual(len(bs), 6)
        self.assertTrue(all(len(b["ids"]) <= 450 for b in bs))
        gold = self.plan["gold"]
        self.assertEqual(sum(i in gold for i in bs[0]["ids"]), 10)
        self.assertTrue(all(sum(i in gold for i in b["ids"]) == 5 for b in bs[1:]))
        real = [i for b in bs for i in b["ids"] if i not in gold]
        self.assertEqual(sorted(real), sorted(self.items))                     # every item exactly once
        self.assertFalse(set(gold) & set(self.items))                          # gold ids never collide with item ids
        self.assertEqual(len({g["src"] for g in gold.values()}), len(gold))    # no gold item twice
        self.assertTrue(all(len(i) == 6 for i in gold))                        # gold ids look like item ids

    def test_deterministic(self):
        again = G.make_plan(self.items, pool(), 59, 450, 10, 5, set(self.items))
        self.assertEqual(again, self.plan)
        self.assertNotEqual(G.make_plan(self.items, pool(), 60, 450, 10, 5, set(self.items))["batches"][0]["ids"], self.plan["batches"][0]["ids"])

    def test_pool_too_small(self):
        with self.assertRaises(AssertionError):
            G.make_plan(self.items, pool(10, 5), 59, 450, 10, 5, set(self.items))


class Gate(unittest.TestCase):
    def setUp(self):
        self.plan = G.make_plan([f"{i:06x}" for i in range(900)], pool(), 59, 450, 10, 5, set())
        self.gold = self.plan["gold"]

    def answers(self, wrong_first=0, wrong_later=0):
        ans = {}
        for b in self.plan["batches"]:
            g = [i for i in b["ids"] if i in self.gold]
            bad = set(g[:wrong_first if b["batch"] == 1 else wrong_later])
            for i in b["ids"]:
                lab = self.gold[i]["label"] if i in self.gold else "pedestrian"
                ans[i] = {"label": "unclear" if i in bad else lab}
        return ans

    def test_pass(self):
        g = G.gate(self.plan, self.answers(wrong_first=1))
        self.assertTrue(all(v["valid"] for v in g.values()))

    def test_first_batch_fails_everything(self):
        g = G.gate(self.plan, self.answers(wrong_first=2), waive_first=False)
        self.assertFalse(any(v["valid"] for v in g.values()))

    def test_waived_first_gate_keeps_batch_1_and_later_batches_judged_alone(self):
        g = G.gate(self.plan, self.answers(wrong_first=4), waive_first=True)
        self.assertTrue(g[1]["valid"] and g[1]["waived"] and not g[1]["first_gate_passed"])
        g = G.gate(self.plan, self.answers(wrong_first=4, wrong_later=1), waive_first=True)
        self.assertTrue(g[1]["valid"])
        self.assertFalse(any(v["valid"] for k, v in g.items() if k > 1))

    def test_later_batch_void_alone(self):
        g = G.gate(self.plan, self.answers(wrong_later=1))           # 4 of 5 = 0.8 < 0.85
        self.assertTrue(g[1]["valid"])
        self.assertFalse(any(v["valid"] for k, v in g.items() if k > 1))


class Routing(unittest.TestCase):
    def test_route_item(self):
        self.assertEqual(G.route_item("pedestrian", "pedestrian"), "accepted")
        self.assertEqual(G.route_item("pedestrian", "other"), "queue")
        self.assertEqual(G.route_item("unclear", "unclear"), "queue")
        self.assertEqual(G.route_item("pedestrian", None), "queue")

    def test_build_route_uses_second_for_primary_only(self):
        prim = {"source": "openbox", "group": "vru", "x": 5.0, "y": 0.0, "range": 5.0, "e": 1.2, "in_vehicle": False}
        far = {**prim, "x": 15.0, "range": 15.0}
        occl = {**prim, "e": 0.3}
        low = {"label": "pedestrian", "confidence": "low"}
        self.assertEqual(B.route(prim, low, second={"route": "accepted"}), "agreed")
        self.assertEqual(B.route(prim, {"label": "pedestrian", "confidence": "high"}, second={"route": "queue"}), "queue")
        self.assertEqual(B.route(far, low, second={"route": "accepted"}), "unresolved")    # not primary: original rule
        self.assertEqual(B.route(occl, low), "unresolved")                                  # occluded: never queued
        self.assertEqual(B.final_label(prim, low, None, "agreed"), "pedestrian")

    def test_kappa(self):
        self.assertAlmostEqual(G.kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]), 1.0)
        self.assertAlmostEqual(G.kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]), 0.0)
        self.assertIsNone(G.kappa([], []))


if __name__ == "__main__":
    unittest.main()
