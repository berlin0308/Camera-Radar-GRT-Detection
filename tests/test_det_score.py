"""det-v1 scorer (eval/det_score.py): matching rules of docs/designs/detection-protocol.md §4.1, AP, FP-per-frame threshold, bootstrap."""
import math
import random
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402
from eval.det_score import Truth  # noqa: E402


def ped(x, y, kind="counted", cap=0):
    return Truth("vru", x, y, 0.5, 0.5, 0.0, kind, cap)


def car(x, y, l=1.6, w=0.5, yaw=0.0, kind="counted", cap=None):
    return Truth("vehicle", x, y, l, w, yaw, kind, S.group_cap(l, w) if cap is None else cap)


def det(g, s, x, y):
    return (g, s, x, y, 0.5, 0.5, 0.0)


class Footprint(unittest.TestCase):
    def test_inside_edge_outside(self):
        self.assertEqual(S.footprint_dist(0, 0, 0, 0, 2, 1, 0), 0.0)
        self.assertEqual(S.footprint_dist(1.0, 0.5, 0, 0, 2, 1, 0), 0.0)
        self.assertAlmostEqual(S.footprint_dist(3, 0, 0, 0, 2, 1, 0), 2.0)
        self.assertAlmostEqual(S.footprint_dist(4, 4.5, 0, 0, 2, 1, 0), math.hypot(3, 4))

    def test_rotated(self):
        self.assertAlmostEqual(S.footprint_dist(0, 3, 0, 0, 2, 1, math.pi / 2), 2.0)
        self.assertAlmostEqual(S.footprint_dist(3, 0, 0, 0, 2, 1, math.pi / 2), 2.5)


class Matching(unittest.TestCase):
    def test_strict_radius(self):
        r = S.match_frame([det("vru", 0.9, 6.0, 0.0)], [ped(5.0, 0.0)], "near")
        self.assertEqual(r["vru"], [(0.9, False)])          # exactly 1.0 m: no match
        r = S.match_frame([det("vru", 0.9, 5.99, 0.0)], [ped(5.0, 0.0)], "near")
        self.assertEqual(r["vru"], [(0.9, True)])

    def test_vehicle_footprint(self):
        # a whole-car detection 2.3 m behind a 1.6 x 0.5 m surface box: centre distance 2.3, footprint distance 2.05 < 2.5
        r = S.match_frame([det("vehicle", 0.8, 8.3, 0.0)], [car(6.0, 0.0, l=0.5, w=1.6)], "near")
        self.assertEqual(r["vehicle"], [(0.8, True)])
        r = S.match_frame([det("vehicle", 0.8, 8.3, 0.0)], [car(6.0, 0.0, l=0.5, w=1.6)], "near", centre_only=True, radius={"vehicle": 2.0})
        self.assertEqual(r["vehicle"], [(0.8, False)])

    def test_duplicate_is_fp(self):
        r = S.match_frame([det("vru", 0.9, 5.0, 0.0), det("vru", 0.8, 5.3, 0.0)], [ped(5.0, 0.0)], "near")
        self.assertEqual(r["vru"], [(0.9, True), (0.8, False)])
        self.assertEqual(r["dup"]["vru"], 1)

    def test_ignore_capacity(self):
        t = [ped(5.0, 0.0, kind="ignore", cap=1)]
        r = S.match_frame([det("vru", 0.9, 5.1, 0.0), det("vru", 0.8, 5.2, 0.0)], t, "near")
        self.assertEqual(r["vru"], [(0.8, False)])           # first absorbed, second a false positive
        self.assertEqual(r["absorbed"]["vru"], 1)
        self.assertEqual(r["n"]["vru"], 0)

    def test_ignore_is_class_specific(self):
        t = [ped(5.0, 0.0, kind="ignore", cap=1)]
        r = S.match_frame([det("vehicle", 0.9, 5.0, 0.0)], t, "near")
        self.assertEqual(r["vehicle"], [(0.9, False)])

    def test_group_region(self):
        g = car(10.0, 0.0, l=11.0, w=0.6)                    # ceil(11 / 4.5) - 1 = 2 extra
        self.assertEqual(g.cap, 2)
        ds = [det("vehicle", s, 10.0 + dx, 0.0) for s, dx in [(0.9, 0.0), (0.8, 3.0), (0.7, -3.0), (0.6, 4.5)]]
        r = S.match_frame(ds, [g], "far")
        self.assertEqual(r["vehicle"], [(0.9, True), (0.6, False)])
        self.assertEqual(r["absorbed"]["vehicle"], 2)
        self.assertEqual(S.group_cap(5.9, 1.0), 0)

    def test_wrong_class(self):
        r = S.match_frame([det("vehicle", 0.9, 5.0, 0.0)], [ped(5.0, 0.0)], "near")
        self.assertEqual(r["vehicle"], [(0.9, False)])
        self.assertEqual(r["vru"], [])
        self.assertEqual(r["n"]["vru"], 1)

    def test_bucket_edges(self):
        # GT at 10.2 m (far), detection at 9.6 m (near) matches it: neither right nor wrong in "near"
        r = S.match_frame([det("vru", 0.9, 9.6, 0.0)], [ped(10.2, 0.0)], "near")
        self.assertEqual(r["vru"], [])
        self.assertEqual(r["n"]["vru"], 0)
        r = S.match_frame([det("vru", 0.9, 9.6, 0.0)], [ped(10.2, 0.0)], "far")
        self.assertEqual(r["vru"], [(0.9, True)])
        self.assertEqual(S.match_frame([], [ped(10.0, 0.0)], "near")["n"]["vru"], 0)   # half-open
        self.assertEqual(S.match_frame([], [ped(10.0, 0.0)], "far")["n"]["vru"], 1)

    def test_edge_band_and_drop(self):
        # FOV edge at az = 56.3 deg (left of the sensor, y < 0 in this convention): az = -atan2(y, x)
        def at(r, az):
            a = math.radians(-az)
            return r * math.cos(a), r * math.sin(a)
        x, y = at(8.0, 57.0)                                  # just outside, within the band
        r = S.match_frame([det("vru", 0.9, x, y)], [], "near")
        self.assertEqual(r["vru"], [])
        self.assertEqual(r["fp_in_band"]["vru"], 1)
        x, y = at(8.0, 55.0)                                  # inside, 8 sin(1.3 deg) = 0.18 m from the edge: band
        self.assertEqual(S.match_frame([det("vru", 0.9, x, y)], [], "near")["vru"], [])
        x, y = at(8.0, 40.0)                                  # well inside: false positive
        self.assertEqual(S.match_frame([det("vru", 0.9, x, y)], [], "near")["vru"], [(0.9, False)])
        x, y = at(8.0, 75.0)                                  # far outside: dropped
        r = S.match_frame([det("vru", 0.9, x, y)], [], "near")
        self.assertEqual((r["vru"], r["fp_in_band"]["vru"]), ([], 0))
        self.assertGreater(S.region_margin(5.0, 0.0), 0)
        self.assertLess(S.region_margin(23.0, 0.0), 0)

    def test_long_footprint_past_the_band_still_matches(self):
        # an 11 m bus box centred just inside the far range edge; a detection on its outer end, 3 m past the edge
        bus = car(21.0, 0.0, l=11.0, w=2.5)
        r = S.match_frame([det("vehicle", 0.9, 25.0, 0.0)], [bus], "all")
        self.assertEqual(r["vehicle"], [(0.9, True)])

    def test_gt_outside_region_not_counted(self):
        self.assertEqual(S.match_frame([], [ped(0.0, -6.0)], "near")["n"]["vru"], 0)   # az = 90 deg


class Legacy(unittest.TestCase):
    """With region, buckets, capacities and ignore off and centre radii {1, 2}, the scorer equals bev_box_head.score."""

    def test_equals_bev_box_head_score(self):
        from detect.bev_box_head import score
        rng = random.Random(3)
        preds, teacher = {}, {}
        for f in range(40):
            k = ("t", f)
            teacher[k] = [(g, rng.uniform(-20, 20), rng.uniform(-20, 20), 1, 1, 0) for g in ("vru", "vehicle") for _ in range(rng.randint(0, 4))]
            preds[k] = [(g, round(rng.random(), 2), rng.uniform(-20, 20), rng.uniform(-20, 20), 1, 1, 0) for g in ("vru", "vehicle") for _ in range(rng.randint(0, 12))]
            for b in teacher[k][:2]:                        # some near hits
                preds[k].append((b[0], round(rng.random(), 2), b[1] + rng.uniform(-0.8, 0.8), b[2] + rng.uniform(-0.8, 0.8), 1, 1, 0))
        ref = score(preds, teacher, 0.3)
        for g in S.GROUPS:
            ser = S.Series(1)
            for k in sorted(teacher):
                tr = [Truth(b[0], b[1], b[2], 1, 1, 0) for b in teacher[k]]
                m = S.match_frame(preds[k], tr, None, region=False, centre_only=True, radius={"vru": 1.0, "vehicle": 2.0})
                ser.add(m[g], m["n"][g], 0, k)
            ser.freeze()
            self.assertAlmostEqual(ser.value(), ref[g][f"AP@{ {'vru': 1.0, 'vehicle': 2.0}[g]}"], places=6)
            self.assertAlmostEqual(ser.recall_at(0.3), ref[g][f"recall@{ {'vru': 1.0, 'vehicle': 2.0}[g]}"], places=6)


class Thresholds(unittest.TestCase):
    def _series(self, entries_per_frame):
        s = S.Series(1)
        for f, e in enumerate(entries_per_frame):
            s.add(e, sum(t for _, t in e), 0, ("t", f))
        return s.freeze()

    def test_fppf(self):
        val = self._series([[(0.9, True), (0.5, False)], [(0.8, False)], [], [], [], [], [], [], [], []])   # 10 frames
        self.assertEqual(S.threshold_at_fppf(val, 0.1), 0.8)          # 1 FP / 10 frames at t = 0.8
        self.assertIsNone(S.threshold_at_fppf(self._series([[(0.9, False)]]), 0.1))
        rep = S.fppf_report(val, val)
        self.assertEqual(rep["status"], "ok")
        test = self._series([[(0.9, False), (0.85, False), (0.81, False)]] + [[]] * 9)
        self.assertEqual(S.fppf_report(val, test)["status"], "not transferable")
        self.assertEqual(S.fppf_report(self._series([[(0.9, False)]]), val)["status"], "n/a")

    def test_fppf_matches_a_plain_loop(self):
        import random as R
        rng = R.Random(5)
        s = self._series([[(round(rng.random(), 2), rng.random() < 0.3) for _ in range(rng.randint(0, 6))] for _ in range(80)])
        for target in (0.0, 0.05, 0.1, 0.5, 2.0):
            best = None
            for t in sorted(set(s.sc), reverse=True):
                if s.fp_per_frame(t) <= target:
                    best = t
                else:
                    break
            self.assertEqual(S.threshold_at_fppf(s, target), best, target)


class Bootstrap(unittest.TestCase):
    def test_paired_shift(self):
        a, b = S.Series(5), S.Series(5)
        for f in range(20):
            a.add([(0.9, True)], 1, f % 5, ("t", f))
            b.add([(0.9, True)], 2, f % 5, ("t", f))
        a.freeze(), b.freeze()
        W = S.boot_weights(5, n=200)
        p = S.paired(a, b, W)
        self.assertGreater(p["diff"], 0)
        self.assertAlmostEqual(p["ci"][0], p["ci"][1], places=6)       # a constant gap has zero width
        self.assertTrue(np.array_equal(W, S.boot_weights(5, n=200)))   # seeded

    def test_blocks(self):
        self.assertEqual(S.blocks_of([100.0, 109.9, 110.0, 131.0], 100.0).tolist(), [0, 0, 1, 3])


if __name__ == "__main__":
    unittest.main()
