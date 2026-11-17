"""Real capture batch A labels (realworld/det_stage.py, det_views.py, det_second.py, det_claude.py): the pure rules and the page template."""
import math
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from realworld import det_second as D2
from realworld import det_stage as DS

REPO = Path(__file__).resolve().parents[1]


class Config(unittest.TestCase):
    def test_approved_constants(self):
        rw = yaml.safe_load(open(REPO / "configs/det_protocol_rw.yaml"))
        self.assertEqual((rw["version"], rw["batch"]), ("det-gt-rw-A-v1", "A"))
        self.assertEqual(rw["claude"]["cap_usd"], 25.0)                                # D6
        self.assertEqual((rw["gpu"]["stop_h"], rw["gpu"]["compute_cap"], rw["gpu"]["ledger"]), (1.0, "8.6", "rwdet"))
        self.assertEqual((rw["second_rater"]["gold_per_page"], rw["second_rater"]["gold_min_correct"]), (10, 9))   # D2
        self.assertEqual(rw["second_rater"]["scope"], "all_items")                     # D1
        self.assertTrue(rw["rows"]["exclude_static"])                                  # D8
        self.assertEqual(sum(rw["pilot"]["per_condition"].values()), rw["pilot"]["n"])

    def test_batch_b_differs_only_where_stated(self):
        a = yaml.safe_load(open(REPO / "configs/det_protocol_rw.yaml"))
        b = yaml.safe_load(open(REPO / "configs/det_protocol_rw_B.yaml"))
        self.assertEqual((b["version"], b["batch"], b["data_root"]), ("det-gt-rw-B-v1", "B", "realworld_B"))
        for k in ("rows", "brightness", "bev_band_above_ground_m"):
            self.assertEqual(b[k], a[k], k)
        for k in ("scope", "blind", "rater", "collection", "page_size"):
            self.assertEqual(b["owner_review"][k], a["owner_review"][k], k)
        self.assertEqual((b["audit"]["per_stratum"], b["audit"]["max_errors"]), (a["audit"]["per_stratum"], a["audit"]["max_errors"]))
        self.assertEqual(b["audit"]["strata"], ["high_vru_night", "high_vehicle"])        # all night
        self.assertEqual(b["pilot"]["max_high_errors_night"], a["pilot"]["max_high_errors_night"])
        self.assertEqual(sum(b["pilot"]["per_condition"].values()), b["pilot"]["n"])
        self.assertEqual(b["gpu"]["compute_cap"], "8.6")
        self.assertNotEqual(b["gpu"]["ledger"], a["gpu"]["ledger"])
        self.assertTrue(set(b["vxn_cache"].split("_")) & {"B"} and set(b["openbox_cache"].split("_")) & {"B"})

    def test_protocol_loader_defaults_to_batch_a(self):
        from realworld import det_build as DB, rw_protocol as P
        self.assertEqual(P.rel(), "configs/det_protocol_rw.yaml")
        self.assertEqual(DB.RW["batch"], "A")
        self.assertFalse(DB.PILOT_ON_PAGES)                                             # batch A had its own pilot page
        self.assertEqual(DB.conditions_text(), ("day and night", "day/dusk and night"))
        with self.assertRaises(SystemExit):
            P.check_root(P.load(), REPO)                                                # not batch A's data root


class Brightness(unittest.TestCase):
    def test_gamma(self):
        self.assertEqual(DS.gamma_for(100.0), 1.0)
        self.assertEqual(DS.gamma_for(60.0), 1.0)
        self.assertEqual(DS.gamma_for(float("nan")), 1.0)
        g = DS.gamma_for(15.4)
        self.assertAlmostEqual(255 * (15.4 / 255) ** g, 90.0, places=6)
        img = np.full((4, 4, 3), 15, np.uint8)
        self.assertEqual(DS.apply_gamma(img, 1.0) is img, True)
        self.assertGreater(int(DS.apply_gamma(img, g)[0, 0, 0]), 80)


class LabelRows(unittest.TestCase):
    def test_rules(self):
        rows = np.array([0, 4, 8, 12, 16])
        lts = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        scans = np.array([0.0, 1.0, 2.0005, 3.5, 4.0, 5.0])        # row 8 within 1 ms; row 12 has no scan within 1 ms
        keep = np.array([True, True, True, True, False])
        static = np.array([False, True, False, False, False])
        out = DS.label_rows(rows, lts, lts, scans, keep, static, set(), 1e-3)
        self.assertEqual(out.tolist(), [0, 8])
        out = DS.label_rows(rows, lts, lts, scans, keep, static, {0.0}, 1e-3)    # sparse scan dropped
        self.assertEqual(out.tolist(), [8])
        out = DS.label_rows(rows, lts, lts, scans, keep, static, set(), 1e-3, covered_ts=np.array([2.0005]))
        self.assertEqual(out.tolist(), [8])


class Pages(unittest.TestCase):
    def test_make_pages(self):
        items = [f"{i:06x}" for i in range(1000)]
        pages = D2.make_pages(items, 450, 10, 61)
        self.assertEqual([len(p["ids"]) for p in pages], [440, 440, 120])
        self.assertEqual(sorted(i for p in pages for i in p["ids"]), items)
        self.assertEqual(pages, D2.make_pages(items, 450, 10, 61))

    def test_gate(self):
        gold = {f"g{i}": "pedestrian" for i in range(10)}
        ans = dict(gold)
        self.assertTrue(D2.gate(ans, gold, 9)["pass"])
        ans["g0"] = "unclear"
        self.assertTrue(D2.gate(ans, gold, 9)["pass"])
        ans["g1"] = "other"
        r = D2.gate(ans, gold, 9)
        self.assertEqual((r["correct"], r["pass"]), (8, False))
        self.assertFalse(D2.gate({}, {}, 9)["pass"])

    def test_draw_gold_mix(self):
        pool = {f"p{i}": "pedestrian" for i in range(20)} | {f"v{i}": "vehicle" for i in range(20)}
        g = D2.draw_gold(pool, 10, np.random.default_rng(0))
        self.assertEqual(len(set(g)), 10)
        self.assertEqual(sum(pool[x] == "pedestrian" for x in g), 6)
        with self.assertRaises(AssertionError):
            D2.draw_gold({"p": "pedestrian"}, 2, np.random.default_rng(0))

    def test_fresh_ids(self):
        taken = {"000001"}
        ids = D2.fresh_ids(np.random.default_rng(0), 50, taken)
        self.assertEqual(len(set(ids)), 50)
        self.assertNotIn("000001", ids)

    def test_draw_pilot_stratified(self):
        key = {}
        k = 0
        for trace, cond in (("t/day", "day_dusk"), ("t/night", "night")):
            for src in ("openbox", "voxelnext"):
                for r in (5.0, 15.0):
                    for _ in range(30):
                        key[f"{k:06x}"] = {"trace": trace, "source": src, "range": r}
                        k += 1
        cond = {"t/day": "day_dusk", "t/night": "night"}
        ids = D2.draw_pilot(key, cond, set(), {"day_dusk": 20, "night": 20}, 67)
        self.assertEqual(len(ids), 40)
        c = Counter((key[i]["trace"], key[i]["source"], key[i]["range"] < 10) for i in ids)
        self.assertEqual(set(c.values()), {5})
        few = {i: v for i, v in key.items() if not (v["source"] == "voxelnext" and v["trace"] == "t/night")}
        ids = D2.draw_pilot(few, cond, set(), {"day_dusk": 20, "night": 20}, 67)
        self.assertEqual(len(ids), 40)


class PageTemplate(unittest.TestCase):
    def test_placeholders_and_db(self):
        page = (REPO / "realworld/det_second_page.html").read_text()
        for t in ("/*__TITLE__*/", "/*__CONFIG__*/{}", "/*__DATA__*/[]"):
            self.assertEqual(page.count(t), 1, t)
        self.assertIn('claude.use("db")', page)
        self.assertIn('rater + "__" + id', page)
        self.assertNotIn("window.claude.db", page)
        self.assertNotIn("claude", page.split("const LABELS")[0].split("<script>")[1])   # nothing reads claude before the labels table


class ClaudeDirs(unittest.TestCase):
    def test_ensure_dirs(self):
        import tempfile
        from realworld.det_claude import ensure_dirs
        with tempfile.TemporaryDirectory() as t:
            cl = Path(t) / "work/claude"
            ensure_dirs(cl)
            ensure_dirs(cl)                                     # idempotent
            self.assertTrue((cl / "raw").is_dir() and (cl / "api").is_dir())
            (cl / "raw" / "batch_0067.txt").write_text("ok")    # the write that failed on 11/15


def _box(group="vru", source="openbox", in_vehicle=False, e=1.5, x=5.0):
    return {"group": group, "source": source, "in_vehicle": in_vehicle, "e": e, "x": x, "y": 0.0, "l": 0.6, "w": 0.6, "yaw": 0.0, "score": 0.9}


class OwnerRouting(unittest.TestCase):
    def test_stratum(self):
        from realworld.det_build import stratum
        hi = lambda lab: {"label": lab, "confidence": "high"}
        self.assertEqual(stratum(_box(), hi("pedestrian"), "day_dusk"), "high_vru_day_dusk")
        self.assertEqual(stratum(_box(), hi("pedestrian"), "night"), "high_vru_night")
        self.assertEqual(stratum(_box("vehicle"), hi("vehicle"), "night"), "high_vehicle")
        self.assertIsNone(stratum(_box(), hi("other"), "night"))
        self.assertIsNone(stratum(_box(), {"label": "pedestrian", "confidence": "medium"}, "night"))
        self.assertIsNone(stratum(_box(in_vehicle=True), hi("pedestrian"), "night"))

    def test_route(self):
        from realworld.det_build import final_label, route
        hi, med = {"label": "pedestrian", "confidence": "high"}, {"label": "pedestrian", "confidence": "medium"}
        po = {"label": "other"}
        self.assertEqual(route(_box(in_vehicle=True), hi, po, "day_dusk", False, set()), "geometry")
        self.assertEqual(route(_box(), hi, po, "day_dusk", False, set()), "owner")              # his label wins
        self.assertEqual(route(_box(), hi, None, "day_dusk", False, set()), "accepted")
        self.assertEqual(route(_box(), med, None, "day_dusk", False, set()), "pending")
        self.assertEqual(route(_box(), hi, None, "night", True, set()), "pending")             # pilot rule
        self.assertEqual(route(_box(), hi, None, "day_dusk", True, set()), "accepted")         # pilot rule is night only
        self.assertEqual(route(_box(), hi, None, "day_dusk", False, {"high_vru_day_dusk"}), "pending")   # failed stratum
        self.assertEqual(route(_box(), hi, None, "day_dusk", False, {"high_vehicle"}), "accepted")
        skip = {"skipped": True}
        self.assertEqual(route(_box(), med, skip, "day_dusk", False, set()), "skipped")         # a skipped non-high item: unresolved
        self.assertEqual(route(_box(), hi, skip, "day_dusk", False, set()), "accepted")         # a skipped high item keeps Claude's
        self.assertEqual(route(_box(), hi, skip, "night", True, set()), "skipped")
        self.assertIsNone(final_label(_box(), med, skip, "skipped"))
        b = _box()
        self.assertEqual(final_label(b, hi, po, "owner"), "other")
        self.assertEqual(final_label(b, hi, None, "accepted"), "pedestrian")
        self.assertIsNone(final_label(b, med, None, "pending"))
        self.assertEqual(final_label(_box(in_vehicle=True), hi, None, "geometry"), "in_vehicle")

    def test_check_counts_state_changes(self):
        from realworld.det_build import check
        key = {"a": _box(), "b": _box(), "c": _box(), "d": _box(e=0.3)}
        claude = {i: {"label": "pedestrian", "confidence": "high"} for i in key}
        # d is occluded (e < 0.5 m): pedestrian and unclear are both ignore regions, so no state change (det-v1's audit error rule)
        human = {"a": {"label": "pedestrian"}, "b": {"label": "other"}, "d": {"label": "unclear"}}
        r = check(list(key), key, claude, human, 1)
        self.assertEqual((r["n"], r["skipped"], r["errors"], r["pass"]), (3, 1, 1, True))
        human["c"] = {"label": "vehicle"}
        r = check(list(key), key, claude, human, 1)
        self.assertEqual((r["errors"], r["pass"]), (2, False))
        # two errors fail the stratum before every audit item is labelled (the unlabelled rest cannot undo it)
        r = check(list(key) + ["e"], key | {"e": _box()}, claude | {"e": claude["a"]}, human, 1)
        self.assertEqual((r["skipped"], r["pass"]), (1, False))

    def test_split_pages(self):
        from realworld.det_build import split_pages
        ids = [str(i) for i in range(1605)]
        pages = split_pages(ids, 400)
        self.assertEqual([len(p) for p in pages], [401, 401, 402, 401])
        self.assertEqual(len(split_pages(ids[:1580], 400)), 4)
        self.assertEqual(len(split_pages([str(i) for i in range(1900)], 400)), 5)
        self.assertEqual(sum(pages, []), ids)
        self.assertEqual(split_pages([], 400), [[]])

    def test_labels_from_dir(self):
        import json
        import tempfile
        from realworld.det_build import labels_from_dir
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "rw_owner_labels"
            d.mkdir()
            (d / "polin__abc123.json").write_text(json.dumps({"id": "polin__abc123", "data": {"label": "vehicle"}, "version": 1}))
            (d / "test-eng__abc123.json").write_text(json.dumps({"label": "other"}))
            (d / "polin__def456.json").write_text(json.dumps({"label": ""}))
            self.assertEqual(labels_from_dir(t, "polin__"), {"abc123": {"label": "vehicle"}})
            self.assertEqual(set(labels_from_dir(t)), {"polin__abc123", "test-eng__abc123"})
            (d / "polin__0aa0aa.json").write_text(json.dumps({"skipped": True, "note": ""}))
            self.assertNotIn("0aa0aa", labels_from_dir(t, "polin__"))
            self.assertEqual(labels_from_dir(t, "polin__", keep_skips=True)["0aa0aa"], {"skipped": True, "note": ""})


class SculptureCheck(unittest.TestCase):
    def test_sculpture_items(self):
        from realworld.det_build import sculpture_items, sculpture_windows
        key = {f"d{k}": {"trace": "t", "row": 50} for k in range(3)} | {"d9": {"trace": "t", "row": 90}}
        key |= {"p1": {"trace": "t", "row": 51}, "p2": {"trace": "t", "row": 52}, "p3": {"trace": "t", "row": 91}, "p4": {"trace": "t", "row": 53}}
        claude = {f"d{k}": {"label": "depiction", "confidence": "high", "reason": "A bronze Statue of a walking man"} for k in range(3)}
        claude["d9"] = {"label": "depiction", "confidence": "high", "reason": "a poster"}
        claude |= {"p1": {"label": "pedestrian", "confidence": "high", "reason": ""}, "p2": {"label": "pedestrian", "confidence": "medium", "reason": ""},
                   "p3": {"label": "pedestrian", "confidence": "high", "reason": ""}, "p4": {"label": "pedestrian", "confidence": "high", "reason": ""}}
        win = lambda b: b["row"] // 10                       # rows 50-53 -> window 5, rows 90-91 -> window 9
        self.assertEqual(sculpture_windows(key, claude, win), {("t", 5)})
        self.assertEqual(sculpture_items(key, claude, win, set()), ["p1", "p4"])
        self.assertEqual(sculpture_items(key, claude, win, {"p4"}), ["p1"])
        self.assertEqual(sculpture_windows(key, claude, win, min_depictions=4), set())


class Prune(unittest.TestCase):
    def test_prune_keeps_audit_and_order(self):
        from realworld.det_build import prune_ids
        self.assertEqual(prune_ids(["a", "b", "c", "d"], {"b", "c"}, {"c"}), ["a", "c", "d"])
        self.assertEqual(prune_ids(["a"], set(), set()), ["a"])


class FrameAudit(unittest.TestCase):
    ITEMS = [(f"t:{r}", "t", r) for r in range(12)]
    BLOCK = {("t", r): r // 2 for r in range(12)}           # 6 blocks of 2 rows

    def draw(self, n, keep=None):
        from unittest import mock
        from realworld.det_build import one_per_block
        with mock.patch("detect.gt_audit.blocks_for", lambda keys: self.BLOCK):
            return one_per_block(self.ITEMS, n, 5, keep)

    def test_keep_continues_the_registered_order(self):
        orig = self.draw(4)
        self.assertEqual(len({self.BLOCK[("t", int(i.split(":")[1]))] for i in orig}), 4)
        self.assertEqual(self.draw(4, {i for i, _, _ in self.ITEMS}), orig)       # everything kept: the same draw
        gone = orig[1]
        new = self.draw(4, {i for i, _, _ in self.ITEMS} - {gone})
        self.assertNotIn(gone, new)
        self.assertTrue(set(orig) - {gone} <= set(new))                         # the kept frames stay
        self.assertEqual(len(new), 4)

    def test_rec_route(self):
        from realworld.det_build import rec_route
        geo = {"id": None, "source": "openbox", "group": "vru", "in_vehicle": True}
        self.assertEqual(rec_route(geo, {}, False), "geometry")
        self.assertEqual(rec_route(geo, {}, True), "dropped")
        self.assertEqual(rec_route({"id": "a"}, {"a": "owner"}, True), "owner")   # an item's own route already says dropped
        with self.assertRaises(AssertionError):
            rec_route({"id": None, "source": "voxelnext", "group": "vru", "in_vehicle": False}, {}, False)

    def test_frame_recall_per_condition(self):
        from realworld.det_build import frame_recall
        z = {"vru": 0, "vehicle": 0}
        per = {"a": {"boxed": {"vru": 3, "vehicle": 1}, "covered": {"vru": 4, "vehicle": 1}, "missed": {"vru": 1, "vehicle": 0}},
               "b": {"boxed": {"vru": 2, "vehicle": 0}, "covered": {"vru": 2, "vehicle": 0}, "missed": z}}
        r = frame_recall(per, {"a": "day_dusk", "b": "night"})
        self.assertEqual(set(r), {"day_dusk", "night", "all"})
        self.assertAlmostEqual(r["day_dusk"]["recall"]["vru"]["recall"], 0.75)
        self.assertAlmostEqual(r["night"]["recall"]["vru"]["recall"], 1.0)
        self.assertAlmostEqual(r["all"]["recall"]["vru"]["recall"], 5 / 6)
        self.assertAlmostEqual(r["all"]["recall_with_ignore_regions"]["vru"]["recall"], 6 / 7)
        self.assertIsNone(r["night"]["recall"]["vehicle"]["recall"])
        self.assertEqual(r["all"]["missed_per_frame"]["vru"], 0.5)

    def test_frame_keys_seeded_and_complete(self):
        from realworld.det_build import frame_keys
        plan = {"frames": {"day_dusk": ["x/a:1", "x/a:2"], "night": ["x/b:3"]}}
        k = frame_keys(plan)
        self.assertEqual(sorted(k), [("day_dusk", "x/a", 1), ("day_dusk", "x/a", 2), ("night", "x/b", 3)])
        self.assertEqual(k, frame_keys(plan))


class BevView(unittest.TestCase):
    def test_bev_points_draws(self):
        from realworld.det_views import bev_points
        b = {"x": 5.0, "y": 0.0, "z": 0.0, "l": 0.6, "w": 0.6, "h": 1.7, "yaw": 0.0}
        img = bev_points(np.array([[5.0, 0.0], [5.2, 0.1], [40.0, 0.0]], np.float16), b)
        self.assertEqual(img.shape, (320, 320, 3))
        self.assertTrue((img == 235).all(-1).any())
        self.assertTrue(math.isfinite(float(img.mean())))


if __name__ == "__main__":
    unittest.main()


class DatasetCard(unittest.TestCase):
    def test_rider_follows_the_deciding_label(self):
        from realworld.dataset_card import rider_of
        self.assertTrue(rider_of({"routing": "owner", "human": {"rider": True}, "claude": {"rider": False}}))
        self.assertFalse(rider_of({"routing": "owner", "human": {"rider": False}, "claude": {"rider": True}}))
        self.assertTrue(rider_of({"routing": "accepted", "human": None, "claude": {"rider": True}}))
        self.assertFalse(rider_of({"routing": "unresolved", "human": None, "claude": {"rider": True}}))

    def test_tally(self):
        from eval.det_score import Truth
        from realworld.dataset_card import tally
        tr = {("t", 1): [Truth("vru", 5.0, 0.0, 0.5, 0.5, 0.0), Truth("vru", 15.0, 0.0, 0.5, 0.5, 0.0), Truth("vehicle", 8.0, 2.0, 4.0, 2.0, 0.0),
                         Truth("vru", 3.0, 1.0, 0.0, 0.0, 0.0, "ignore", 1, "occluded")],
              ("t", 2): []}
        recs = [{"trace": "t", "row": 1, "final": "pedestrian", "routing": "owner", "human": {"rider": True}}]
        c = tally(tr, recs, {("t", 1): 0, ("t", 2): 0}, [("t", 1), ("t", 2)])
        self.assertEqual((c["counted_vru"], c["near_vru"], c["counted_vehicle"], c["ignore_vru"]), (2, 1, 1, 1))
        self.assertEqual((c["empty_frames"], c["frames"], c["blocks"], c["riders"]), (1, 2, 1, 1))

    def test_power_helpers(self):
        from realworld.dataset_card import count_matched, halfwidth
        self.assertAlmostEqual(count_matched(0.08, 184, 736), 0.04)
        self.assertTrue(math.isnan(halfwidth(np.array([np.nan] * 30))))
        v = np.r_[np.linspace(0, 1, 101), [np.nan] * 5]
        self.assertAlmostEqual(halfwidth(v), 0.475, places=6)
