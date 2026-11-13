"""detect/motion_blank_check.py (B15): the sample excludes the audit set and is seeded, the blank request differs from the pass's request only in the image blocks, the statistics
and the pre-registered reading behave. No data, no network, no API."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("IQ1M_DATA", str(REPO))

import numpy as np  # noqa: E402

from detect import motion_blank_check as BC  # noqa: E402
from detect import motion_pass as MP  # noqa: E402
from detect.motion_rubric_v1 import EXAMPLES  # noqa: E402


def fake_consensus(n_each: int = 60) -> dict:
    out, k = {}, 0
    for g in ("vru", "vehicle"):
        for lab, dis in (("moving", False), ("stopped", False), ("unsure", False), ("unsure", True), ("ignore", False)):
            for _ in range(n_each):
                out[f"p{k:06x}"] = {"group": g, "label": lab, "disagree": dis}
                k += 1
    return out


class SampleTests(unittest.TestCase):
    def test_sample_is_seeded_stratified_and_leaves_the_audit_set_alone(self):
        cons = fake_consensus()
        audit = set(sorted(cons)[::5])
        s1, s2 = BC.draw(cons, audit, set()), BC.draw(cons, audit, set())
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1["items"]), sum(BC.ALLOC.values()))
        self.assertFalse(set(s1["items"]) & audit)
        self.assertFalse(any(cons[i]["label"] == "ignore" for i in s1["items"]))
        for (g, st), n in BC.ALLOC.items():
            self.assertEqual(sum(1 for v in s1["items"].values() if (v["group"], v["stratum"]) == (g, st)), n)
        self.assertNotEqual(BC.draw(cons, audit, set(), seed=BC.SEED + 1)["items"].keys(), s1["items"].keys())

    def test_unavailable_items_and_gold_ids_are_never_drawn(self):
        cons = fake_consensus()
        cons["g01"] = {"group": "vru", "label": "moving", "disagree": False}
        gone = set(sorted(cons)[:30])
        s = BC.draw(cons, set(), gone)
        self.assertNotIn("g01", s["items"])
        self.assertFalse(set(s["items"]) & gone)

    def test_a_pool_too_small_stops(self):
        with self.assertRaises(SystemExit):
            BC.draw(fake_consensus(5), set(), set())

    def test_the_tracked_sample_matches_the_allocation(self):
        import json
        s = json.loads((REPO / "docs/designs/motion-rubric/blank_check_sample.json").read_text())
        self.assertEqual(len(s["items"]), sum(BC.ALLOC.values()))
        self.assertEqual(s["seed"], BC.SEED)


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        (t / "img").mkdir()
        for k, ext in (("cam", "jpg"), ("bev", "png")):
            (t / "img" / f"px_{k}.{ext}").write_bytes(b"REAL" + k.encode())
            (t / f"px_{k}.{ext}").write_bytes(b"GREY" + k.encode())
        self.old = MP.IMG
        MP.IMG = t / "img"
        self.files = {f"{cid}_{v}": f"file_{cid}_{v}" for cid, _, _ in EXAMPLES for v in ("cam.jpg", "bev.png")}
        self.t = t

    def tearDown(self):
        MP.IMG = self.old
        self.tmp.cleanup()

    def image_data(self, req) -> list:
        c = req["params"]["messages"][0]["content"]
        return [b["source"].get("data") for b in c[-4:] if b["type"] == "image"]

    def test_only_the_image_blocks_differ(self):
        import base64
        base = MP.request("px", self.files, "opus")
        for arm, grey in (("retest", ()), ("cam_blank", ("cam",)), ("both_blank", ("cam", "bev"))):
            r = BC.blank_request("px", self.files, "opus", arm, self.t)
            self.assertEqual(r["custom_id"], f"{arm}__px")
            self.assertEqual({k: v for k, v in r["params"].items() if k != "messages"}, {k: v for k, v in base["params"].items() if k != "messages"})
            cb, cr = base["params"]["messages"][0]["content"], r["params"]["messages"][0]["content"]
            self.assertEqual(len(cb), len(cr))
            for pos, (x, y) in enumerate(zip(cb, cr)):
                if pos == len(cb) - 3 and "cam" in grey or pos == len(cb) - 1 and "bev" in grey:
                    self.assertEqual(y["type"], "image")
                    self.assertEqual(y["source"]["media_type"], x["source"]["media_type"])
                    self.assertTrue(base64.b64decode(y["source"]["data"]).startswith(b"GREY"))
                else:
                    self.assertEqual(x, y, f"block {pos} differs in arm {arm}")

    def test_the_model_id_is_the_only_difference_between_models(self):
        a, b = BC.blank_request("px", self.files, "opus", "cam_blank", self.t), BC.blank_request("px", self.files, "fable", "cam_blank", self.t)
        a["params"]["model"] = b["params"]["model"]
        self.assertEqual(a, b)

    def test_no_radar_or_speed_in_any_request(self):
        r = BC.blank_request("px", self.files, "fable", "both_blank", self.t)
        txt = str(r["params"]["system"]).lower() + " ".join(b["text"].lower() for b in r["params"]["messages"][0]["content"] if b["type"] == "text")
        for w in ("doppler", "radar", "automatic speed"):
            self.assertNotIn(w, txt)


class StatsTests(unittest.TestCase):
    def test_kappa_perfect_and_independent(self):
        o = np.array(["moving", "stopped", "unsure", "moving", "stopped", "unsure"] * 10)
        a, e, k = BC.wstats(o.copy(), o, np.ones(len(o)))
        self.assertEqual((a, k), (1.0, 1.0))
        x = np.array(["unsure"] * len(o))                          # a constant answer agrees by chance only
        a, e, k = BC.wstats(x, o, np.ones(len(o)))
        self.assertAlmostEqual(k, 0.0)
        self.assertAlmostEqual(a, e)

    def test_weights_change_the_agreement(self):
        o = np.array(["moving", "stopped"])
        x = np.array(["moving", "unsure"])
        self.assertAlmostEqual(BC.wstats(x, o, np.array([1.0, 1.0]))[0], 0.5)
        self.assertAlmostEqual(BC.wstats(x, o, np.array([3.0, 1.0]))[0], 0.75)

    def test_reading_thresholds(self):
        self.assertTrue(BC.reading(0.9, 0.6, 0.8, 1.0).startswith("PRIORS"))
        self.assertTrue(BC.reading(0.1, 0.6, 0.0, 0.2).startswith("IMAGES"))
        self.assertTrue(BC.reading(0.55, 0.6, 0.5, 0.6).startswith("MIXED"))
        self.assertIn("borderline", BC.reading(0.8, 0.6, 0.7, 0.9))
        self.assertTrue(BC.reading(0.9, 0.2, 0.8, 1.0).startswith("NO VERDICT"))
        self.assertTrue(BC.reading(0.9, float("nan"), 0.8, 1.0).startswith("NO VERDICT"))

    def test_bootstrap_is_seeded_and_brackets_the_point(self):
        rng = np.random.default_rng(0)
        n = 80
        o = rng.choice(["moving", "stopped", "unsure"], n)
        d = {"orig": o, "w": np.ones(n), "stratum": np.array(["a/x"] * 40 + ["b/y"] * 40)}
        for arm in BC.ARMS:
            d[arm] = np.where(rng.random(n) < 0.7, o, "unsure")
        p, lo, hi = BC.boot(d, lambda idx: BC.arm_stats(d, idx), n=200)
        p2, lo2, hi2 = BC.boot(d, lambda idx: BC.arm_stats(d, idx), n=200)
        self.assertTrue(np.array_equal(lo, lo2) and np.array_equal(hi, hi2))
        self.assertEqual(len(p), 10)
        self.assertTrue(np.all(lo[:3] <= p[:3] + 1e-9) and np.all(p[:3] <= hi[:3] + 1e-9))


class CapTests(unittest.TestCase):
    def test_cap_is_ten_dollars_and_the_motion_budget_stays_200(self):
        self.assertEqual(BC.CAP_USD, 10.0)
        self.assertEqual(MP.CAP_USD, 200.0)

    def test_arms_are_the_three_registered_ones(self):
        self.assertEqual(BC.ARMS, {"cam_blank": ("cam",), "both_blank": ("cam", "bev"), "retest": ()})


if __name__ == "__main__":
    unittest.main()
