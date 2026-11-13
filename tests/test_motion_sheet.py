"""detect/motion_rubric_v1.py, motion_pass.py (request building, cost), motion_sheet.py (hash, audit sample) and motion_score.py (Wilson, scoring). No data, no network."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("IQ1M_DATA", str(REPO))

from detect import motion_rubric_v1 as RV  # noqa: E402
from detect import motion_score as SC  # noqa: E402
from detect import motion_sheet as SH  # noqa: E402
from detect import motion_sheet_artifact as AR  # noqa: E402


class RubricTests(unittest.TestCase):
    def test_rubric_md_is_in_sync(self):
        self.assertEqual((REPO / "docs/designs/motion-rubric/rubric.md").read_text(), RV.markdown())

    def test_prompt_never_names_the_automatic_speed_or_radar(self):
        low = RV.system_prompt().lower()
        for w in ("doppler", "radar", "automatic", "m/s"):
            self.assertNotIn(w, low)

    def test_ten_examples_cover_the_four_answers_and_have_the_cards(self):
        self.assertEqual(len(RV.EXAMPLES), 10)
        self.assertEqual({a for _, a, _ in RV.EXAMPLES}, set(RV.ANSWERS))
        for cid, _, why in RV.EXAMPLES:
            self.assertIn(cid, RV.EXAMPLE_D)
            self.assertNotIn("m/s", why)
            for v in ("cam.jpg", "bev.png"):
                self.assertTrue((REPO / "docs/designs/motion-rubric/candidates" / f"{cid}_{v}").exists())

    def test_m02_and_m11_are_moving_in_the_cards(self):
        import json
        with open(REPO / "docs/designs/motion-rubric/chosen.json") as f:
            rows = {r["id"]: r for r in json.load(f)}
        by_orig = {r["orig_id"]: r["proposed"] for r in rows.values()}
        self.assertEqual(by_orig["trap_occluded_0"], "moving")
        self.assertEqual(by_orig["trap_crowd_1"], "moving")


class SheetTests(unittest.TestCase):
    def test_hash_matches_the_page_javascript(self):
        vals = ["motion-v5-gate:g01:moving", "abc", ""]
        js = ("const c=(str,seed=0)=>{let h1=0xdeadbeef^seed,h2=0x41c6ce57^seed;for(let i=0,ch;i<str.length;i++){ch=str.charCodeAt(i);h1=Math.imul(h1^ch,2654435761);"
              "h2=Math.imul(h2^ch,1597334677);}h1=Math.imul(h1^(h1>>>16),2246822507);h1^=Math.imul(h2^(h2>>>13),3266489909);h2=Math.imul(h2^(h2>>>16),2246822507);"
              "h2^=Math.imul(h1^(h1>>>13),3266489909);return 4294967296*(2097151&h2)+(h1>>>0);};console.log(JSON.stringify(['motion-v5-gate:g01:moving','abc',''].map(s=>c(s))))")
        try:
            out = subprocess.check_output(["node", "-e", js]).decode().strip()
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("node not available")
        self.assertEqual(out, str([SH.cyrb53(v) for v in vals]).replace(" ", ""))

    def test_page_uses_the_same_hash_function(self):
        self.assertIn("2654435761", SH.TEMPLATE)
        self.assertIn("/*__DATA__*/null", SH.TEMPLATE)

    def test_audit_sample_oversamples_disagreements(self):
        cons = {}
        for i in range(600):
            g = "vru" if i % 2 else "vehicle"
            ans = ["moving", "stopped"][i % 3 == 0]
            cons[f"p{i}"] = {"group": g, "label": ans, "disagree": False, "opus": {"answer": ans}, "fable": {"answer": ans}}
        for i in range(600, 640):
            cons[f"p{i}"] = {"group": "vru", "label": "unsure", "disagree": True, "opus": {"answer": "moving"}, "fable": {"answer": "stopped"}}
        ids, info = SH.audit_sample(cons, n=100, disagree_n=30)
        self.assertEqual(len(ids), 100)
        self.assertEqual(len(set(ids)), 100)
        self.assertEqual(sum(cons[i]["disagree"] for i in ids), 30)
        self.assertEqual(ids, SH.audit_sample(cons, n=100, disagree_n=30)[0])
        self.assertEqual(info["vru/disagree/moving-stopped"], {"pop": 40, "n": 30})


class ScoreTests(unittest.TestCase):
    def test_wilson(self):
        lo, hi = SC.wilson(80, 100)
        self.assertAlmostEqual(lo, 0.7112, places=3)
        self.assertAlmostEqual(hi, 0.8666, places=3)
        self.assertEqual(SC.wilson(0, 0)[0] != SC.wilson(0, 0)[0], True)

    def test_score_and_bar(self):
        items = {f"a{i}": {"group": "vru", "consensus": "moving", "disagree": False, "opus": "moving", "fable": "moving", "stratum": "vru/agree/moving"} for i in range(100)}
        items |= {f"d{i}": {"group": "vehicle", "consensus": "unsure", "disagree": True, "opus": "moving", "fable": "stopped", "stratum": "vehicle/disagree/moving-stopped"} for i in range(20)}
        key = {"items": items, "strata": {"vru/agree/moving": {"pop": 500, "n": 100}, "vehicle/disagree/moving-stopped": {"pop": 40, "n": 20}}}
        ans = {f"a{i}": {"answer": "moving" if i < 95 else "unsure"} for i in range(100)} | {f"d{i}": {"answer": "stopped" if i < 12 else ("moving" if i < 16 else "unsure")} for i in range(20)}
        s = SC.score(SC.merge_exports([{"audit": ans, "gate": {"correct": 9, "passed": True}, "rater": "yihao"}]), key)
        self.assertEqual(s["rates"]["consensus"]["vru"]["agree"], 95)
        self.assertTrue(s["rates"]["consensus"]["vru"]["bar"])
        self.assertEqual(s["on_disagreements"], {"n": 20, "opus_only_right": 4, "fable_only_right": 12, "neither": 4})
        self.assertEqual(s["rates"]["fable"]["disagreed"]["agree"], 12)
        self.assertAlmostEqual(s["weighted"]["opus"], (95 * 5 + 4 * 2) / (100 * 5 + 20 * 2), places=6)
        self.assertIn("BAR", SC.report(s))

    def test_unanswered_and_unknown_ids(self):
        key = {"items": {"a": {"group": "vru", "consensus": "moving", "disagree": False, "opus": "moving", "fable": "moving", "stratum": "s"}}, "strata": {}}
        s = SC.score({"audit": {"x": {"answer": "moving"}}, "gate": None, "gold": {}, "raters": []}, key)
        self.assertEqual((s["answered"], s["unanswered"], s["unknown_ids"]), (0, 1, ["x"]))


class RowsTests(unittest.TestCase):
    def rows(self):
        a = lambda r, i, ans, c="": {"rater": r, "kind": "a", "id": i, "answer": ans, "comment": c, "t": "x"}
        return [a("yihao", "a1", "moving"), a("yihao", "a2", "stopped", "hmm"), a("yihao", "a3", None),
                {"rater": "yihao", "kind": "g", "id": "g01", "answer": "moving"}, {"rater": "yihao", "kind": "gate", "id": "gate", "correct": 9, "passed": True, "gold": {}},
                {"data": a("test-po", "a1", "ignore")}, {"rater": "odd", "kind": "zzz", "id": "q"}, {"kind": "a", "id": "a9", "answer": "moving"}]

    def test_rows_become_one_export_per_rater(self):
        ex = SC.rows_to_exports(self.rows())
        self.assertEqual(set(ex), {"yihao", "test-po"})
        self.assertEqual(ex["yihao"]["audit"], {"a1": {"answer": "moving", "comment": ""}, "a2": {"answer": "stopped", "comment": "hmm"}})   # a3 has no answer: not counted
        self.assertEqual((ex["yihao"]["gold"], ex["yihao"]["gate"]), ({"g01": "moving"}, {"correct": 9, "passed": True}))
        self.assertEqual(ex["test-po"]["audit"]["a1"]["answer"], "ignore")                                                                  # ArtifactData's {"data": ...} wrapper

    def test_rows_score_like_the_offline_export(self):
        key = {"items": {i: {"group": "vru", "consensus": "moving", "disagree": False, "opus": "moving", "fable": "moving", "stratum": "s"} for i in ("a1", "a2")}, "strata": {}}
        ex = SC.rows_to_exports(self.rows())["yihao"]
        s = SC.score(SC.merge_exports([ex]), key)
        self.assertEqual((s["answered"], s["rates"]["consensus"]["all"]["agree"]), (2, 1))
        self.assertEqual(s["raters"], ["yihao"])

    def test_load_rows_from_a_folder_and_a_list(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "motion_ratings").mkdir()
            for k, r in enumerate(self.rows()[:2]):
                (Path(d) / "motion_ratings" / f"r{k}.json").write_text(json.dumps(r))
            (Path(d) / "list.json").write_text(json.dumps(self.rows()))
            self.assertEqual(len(SC.load_rows(str(Path(d) / "motion_ratings"))), 2)
            self.assertEqual(len(SC.load_rows(str(Path(d) / "list.json"))), 8)


class ArtifactTests(unittest.TestCase):
    def test_artifact_build_is_blind_ordered_and_within_the_publish_limits(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            ids = [f"p{k:04d}" for k in (7, 3, 99, 12)]
            (d / "img_in").mkdir()
            for i in ids:
                (d / "img_in" / f"{i}_cam.jpg").write_bytes(b"j")
                (d / "img_in" / f"{i}_bev.png").write_bytes(b"p")
            key = {"items": {i: {"group": "vru", "consensus": "SECRETLABEL", "disagree": True, "opus": "OPUSANS", "fable": "FABLEANS", "stratum": "SECRETSTRATUM"} for i in ids}, "strata": {}}
            (d / "key.json").write_text(json.dumps(key))
            plan = AR.build(d / "out", d / "key.json", d / "img_in")
            page = (d / "out/index.html").read_text()
            for w in ("SECRETLABEL", "OPUSANS", "FABLEANS", "SECRETSTRATUM", "disagree"):
                self.assertNotIn(w, page)
            data = json.loads(page.split("const DATA = ", 1)[1].split(";\nconst COLL", 1)[0].replace("<\\/", "</"))
            self.assertEqual([x["id"] for x in data["audit"]], ids)                     # the key's order, not sorted, not resampled
            self.assertEqual(len(data["gold"]), 10)
            self.assertEqual(data["gold"][0]["h"], SH.gold_hash("g01", "moving"))     # the confirmed gold key (gold/CONFIRMED.md)
            self.assertEqual(data["gate_min"], 9)
            self.assertNotIn("data:image", page)                                         # images are files, not data URIs
            self.assertTrue(all(len(b) <= 250 for b in plan["batches"]))
            self.assertEqual(sum(len(b) for b in plan["batches"]), plan["n_files"] - 1)
            for b in plan["batches"]:
                for p in b:
                    self.assertTrue((d / "out" / p).is_file())
            self.assertEqual(plan["capabilities"], {"db": {}, "user": {}, "downloads": True})

    def test_page_saves_each_answer_and_restores(self):
        page = AR.TEMPLATE.read_text()
        for needle in ('db.collection(COLL).doc(did).set(', '.where("rater", "==", rater)', "onSnapshot(", "2654435761", "/*__DATA__*/null"):
            self.assertIn(needle, page)


class PassTests(unittest.TestCase):
    def test_request_shape_and_cache_marker(self):
        from detect import motion_pass as MP
        files = {f"{c}_{v}": f"file_{c}_{v}" for c, _, _ in RV.EXAMPLES for v in ("cam.jpg", "bev.png")}
        blocks = MP.prefix_blocks(files)
        self.assertEqual(sum("cache_control" in b for b in blocks), 1)
        self.assertEqual(blocks[-1]["cache_control"], {"type": "ephemeral", "ttl": "1h"})
        self.assertEqual(sum(b["type"] == "image" for b in blocks), 20)
        self.assertEqual({m["id"] for m in MP.MODELS.values()}, {"claude-opus-5-5", "claude-fable-5-1"})

    def test_usd_prices_both_models(self):
        from detect import motion_pass as MP
        self.assertAlmostEqual(MP.usd("opus", 1_000_000, 0), 2.0)                       # Batches halve 4 USD / M
        self.assertAlmostEqual(MP.usd("fable", 0, 1_000_000), 25.0)
        self.assertAlmostEqual(MP.usd("opus", 0, 0, cache_read=1_000_000), 0.2)
        self.assertAlmostEqual(MP.usd("fable", 0, 0, cache_read=1_000_000), 0.25)
        self.assertAlmostEqual(MP.usd("opus", 0, 0, cache_write=1_000_000), 8.0)       # 1-hour write, 2 x the input price, no discount


if __name__ == "__main__":
    unittest.main()
