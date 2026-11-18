"""The frozen motion-v5 label set (detect/motion_v5.py, v5 6.1): its hash matches its manifest and the manifest's inputs match the label pin of
explore/motion-audit; the per-fold near counts on det-v1-dev S0 counted truths match docs/explore/motion-audit.md section 2; the rule holds record by record.
Reads the frozen files under $IQ1M_DATA (skipped where they are not on disk). CPU only."""
import json
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIN = REPO / "docs/explore/motion-audit-assets/label_pin.json"
# motion-audit.md section 2, column "6.1 after adjudication (VRU + vehicle)", and "automatic only": moving / stopped / unknown, near, S0 counted truths
NEAR = {"fifth|vru": ([141, 60, 76], [154, 73, 50]), "fifth|vehicle": ([247, 39, 192], [340, 46, 92]),
        "central|vru": ([416, 188, 275], [431, 237, 211]), "central|vehicle": ([1285, 664, 612], [1294, 862, 405]),
        "ptbreeze|vru": ([379, 197, 438], [487, 211, 316]), "ptbreeze|vehicle": ([1384, 314, 621], [1448, 362, 509])}


def frozen():
    try:
        from detect import motion_v5 as M
    except SystemExit as e:                                   # iq1m_paths: no data root
        raise unittest.SkipTest(str(e))
    if not (M.OUT / "MANIFEST.json").exists():
        raise unittest.SkipTest(f"no frozen set at {M.OUT}")
    return M


class FrozenSetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.M = frozen()
        cls.man = json.load(open(cls.M.OUT / "MANIFEST.json"))
        cls.recs = list(cls.M.load().values())

    def test_hash_matches_manifest_and_inputs_match_the_pin(self):
        M, man = self.M, self.man
        self.assertEqual(M.sha(M.OUT / "labels.json"), man["labels_sha256"])
        for p, h in man["inputs_sha256"].items():
            self.assertEqual(M.sha(Path(M.DATA) / p), h, p)
        pin = json.load(open(PIN))["sha256"]
        self.assertEqual({p: man["inputs_sha256"][p] for p in pin}, pin)
        self.assertEqual(man["label_pin"]["differ"], [])

    def test_near_counts_match_motion_audit_section_2(self):
        got = self.man["counts_s0_counted_truths"]
        for cell, (auto, v5) in NEAR.items():
            self.assertEqual(got[f"{cell}|near"], {"auto": auto, "motion-v5": v5}, cell)
            self.assertEqual(got[f"{cell}|far"]["auto"], got[f"{cell}|far"]["motion-v5"], cell)          # far boxes keep the automatic label
        self.assertEqual(self.M.counts(self.recs, True), got)                                          # recomputed from the frozen file

    def test_rule(self):
        con = json.load(open(self.M.MV / "consensus.json"))
        for r in self.recs:
            if r["auto"] != "unknown":
                self.assertEqual((r["motion"], r["from"]), (r["auto"], "auto"))
            elif r["from"] == "consensus":
                self.assertLess(r["range"], self.M.NEAR)
                self.assertEqual(r["motion"], con[r["item"]]["label"])
                self.assertIn(r["motion"], ("moving", "stopped"))
            else:
                self.assertEqual(r["motion"], "unknown")
                self.assertTrue(r["item"] is None or con[r["item"]]["label"] in ("unsure", "ignore"))
        self.assertEqual({r["fold"] for r in self.recs}, {"fifth", "central", "ptbreeze"})

    def test_adjudication_changes_no_label(self):
        by_item = {r["item"]: r for r in self.recs if r["item"]}
        adj = self.man["audit"]["adjudication"]
        self.assertEqual(adj["answers"]["p8b5678"], "unsure")
        self.assertEqual(by_item["p8b5678"]["motion"], "moving")
        akey = json.load(open(self.M.MV / "sheet/audit_key.json"))["items"]
        for i in adj["answers"]:
            self.assertEqual(by_item[i]["motion"], akey[i]["consensus"])
        a = self.man["audit"]
        self.assertEqual([a["raw"][g]["agree"] for g in ("vru", "vehicle")], [18, 23])
        self.assertEqual([a["adjudicated"][g]["agree"] for g in ("vru", "vehicle")], [24, 24])
        self.assertEqual([a["raw"]["vru"]["pass"], a["adjudicated"]["vru"]["pass"]], [False, True])


if __name__ == "__main__":
    unittest.main()
