"""realworld/curate.py: keep / drop rules, the dark-window evidence rule, sync shares, ranging and the config copy of v4's constants."""
import math
import unittest
from pathlib import Path

import numpy as np
import yaml

from realworld import curate as C

REPO = Path(__file__).resolve().parents[1]


def win(**kw):
    w = {"indoor": False, "pitch": 1.0, "roll": 0.0, "unsynced_share": 0.0, "duration_s": 10.0, "n_person": 1, "n_vehicle": 0}
    w.update(kw)
    return w


class Decide(unittest.TestCase):
    def setUp(self):
        self.c = C.cfg()

    def test_keep(self):
        self.assertEqual(C.decide(win(), self.c, True), "")
        self.assertEqual(C.decide(win(n_person=0, n_vehicle=2), self.c, True), "")

    def test_reasons_in_order(self):
        self.assertEqual(C.decide(win(indoor=True, pitch=30.0), self.c, False), "indoor_unreviewed")
        self.assertEqual(C.decide(win(indoor=True, pitch=30.0), self.c, True), "indoor")
        self.assertEqual(C.decide(win(pitch=8.5), self.c, True), "tilted")
        self.assertEqual(C.decide(win(roll=-7.0), self.c, True), "tilted")
        self.assertEqual(C.decide(win(unsynced_share=0.3), self.c, True), "sync")
        self.assertEqual(C.decide(win(duration_s=4.0), self.c, True), "short")
        self.assertEqual(C.decide(win(n_person=0), self.c, True), "empty")

    def test_tilt_bounds_inclusive_and_nan(self):
        self.assertEqual(C.decide(win(pitch=8.0, roll=-6.9), self.c, True), "")
        self.assertEqual(C.decide(win(pitch=float("nan"), roll=float("nan")), self.c, True), "")

    def test_dark_window_counts_voxelnext(self):
        self.assertEqual(C.evidence((0, 0), (2, 1), 15.0, self.c), (2, 1))
        self.assertEqual(C.evidence((1, 0), (0, 3), 15.0, self.c), (1, 3))
        self.assertEqual(C.evidence((0, 0), (2, 1), 90.0, self.c), (0, 0))        # day: camera only
        self.assertEqual(C.evidence((1, 0), None, 15.0, self.c), (1, 0))          # no cache
        self.assertEqual(C.evidence((1, 0), (5, 0), float("nan"), self.c), (1, 0))


class Override(unittest.TestCase):
    def test_override(self):
        self.assertEqual(C.override("", None), (True, ""))
        self.assertEqual(C.override("empty", None), (False, "empty"))
        self.assertEqual(C.override("empty", {"keep": True, "why": "people between frames"}), (True, "override: people between frames"))
        self.assertEqual(C.override("", {"keep": False, "why": "team only"}), (False, "override: team only"))


class Helpers(unittest.TestCase):
    def test_unsynced(self):
        rts = np.array([0.0, 0.05, 0.10, 0.50])
        other = np.array([0.0, 0.1])
        self.assertEqual(C.unsynced_share(rts, other, 0.05).tolist(), [False, False, False, True])

    def test_indoor_mask_inclusive(self):
        self.assertEqual(C.indoor_mask([[1, 2], [4, 4]], 6).tolist(), [False, True, True, False, True, False])

    def test_ranged(self):
        c = C.cfg()
        uv = np.array([[100, 150], [100, 160], [102, 155], [100, 105], [500, 150]], float)   # 3 in the core, 1 above it, 1 outside
        ok = np.ones(5, bool)
        xy = np.array([[5, 0], [6, 0], [5.5, 0], [1, 0], [2, 0]], float)
        r, az = C.ranged(uv, ok, xy, (80, 100, 120, 200), c)
        self.assertAlmostEqual(r, np.percentile([5, 6, 5.5], 20))
        self.assertAlmostEqual(az, 0.0)
        self.assertIsNone(C.ranged(uv, ok, xy, (480, 100, 520, 200), c))

    def test_lift(self):
        c = C.cfg()
        dark = np.full((1080, 1920, 3), 15, np.uint8)
        img, lifted = C.lift(dark, c)
        self.assertTrue(lifted)
        self.assertTrue(math.isclose(float(img[500, 900, 0]), c["objects"]["lift_target_luma"], abs_tol=2))
        self.assertFalse(C.lift(np.full((1080, 1920, 3), 100, np.uint8), c)[1])


class ConfigMatchesV4(unittest.TestCase):
    def test_constants_and_indoor_ranges(self):
        v4 = yaml.safe_load(open(REPO / "configs/realworld_v4.yaml"))
        c = C.cfg()
        self.assertEqual(c["condition"], v4["condition"])
        self.assertEqual(c["tilt"]["pitch_range_deg"], v4["windows"]["pitch_range_deg"])
        self.assertEqual(c["tilt"]["roll_range_deg"], v4["windows"]["roll_range_deg"])
        self.assertEqual(c["static_speed_max"], v4["windows"]["static_speed_max"])
        for cap, ranges in v4["indoor_windows"].items():
            self.assertEqual(c["indoor_windows"][cap], ranges, cap)
        self.assertEqual({cap: c["batches"][cap] for cap in v4["captures"]}, {cap: "A" for cap in v4["captures"]})   # real capture batch A
        self.assertEqual(sorted(cap for cap, b in c["batches"].items() if b == "A"), sorted(v4["captures"]))   # a later batch adds no A capture
        det = yaml.safe_load(open(REPO / "configs/det_protocol.yaml"))
        self.assertEqual(c["objects"]["vxn_thresh"], det["candidates"]["vxn_thresh"])


class BatchTilt(unittest.TestCase):
    def test_batch_b_pitch_only(self):
        c = C.cfg()
        a, b = C.batch_cfg(c, "A"), C.batch_cfg(c, "B")
        self.assertEqual(a["tilt"], c["tilt"])                           # batch A: v4's envelope, unchanged
        self.assertEqual(a["tilt"]["pitch_range_deg"], [-5.0, 8.0])
        self.assertEqual(b["tilt"]["pitch_range_deg"], [-10.0, 8.0])
        self.assertEqual(b["tilt"]["roll_range_deg"], c["tilt"]["roll_range_deg"])
        self.assertEqual(C.decide(win(pitch=-7.0), b, True), "")
        self.assertEqual(C.decide(win(pitch=-7.0), a, True), "tilted")
        self.assertEqual(C.decide(win(pitch=-14.7), b, True), "tilted")


class SensorFaults(unittest.TestCase):
    def test_zero_fill(self):
        from realworld import sensor_faults as F
        x = np.ones(5000, np.int16)
        x[10:13] = 0                                   # a few exact zeros in a complete frame: not zero fill
        self.assertEqual(F.zero_fill(x), 0)
        self.assertEqual(F.longest_zero_run(x), 3)
        x[1000:1000 + F.ZERO_RUN] = 0                  # one lost UDP packet
        x[3000:4500] = 0
        self.assertEqual(F.zero_fill(x), F.ZERO_RUN + 1500)
        self.assertEqual(F.longest_zero_run(x), 1500)
        self.assertEqual(F.zero_fill(np.zeros(800, np.int16)), 800)

    def test_gaps(self):
        from realworld import sensor_faults as F
        ts = np.r_[np.arange(0, 1.0, 0.1), np.arange(1.3, 2.0, 0.1)]     # 0.9 -> 1.3: 3 scans missing
        g = F.gaps(ts, 0.1)
        self.assertEqual((g["gaps"], g["missing"]), (1, 3))
        self.assertAlmostEqual(g["max_step_s"], 0.4)
        self.assertTrue(g["monotonic"])
        self.assertEqual(F.gaps(np.arange(0, 1, 0.1), 0.1)["missing"], 0)


if __name__ == "__main__":
    unittest.main()
