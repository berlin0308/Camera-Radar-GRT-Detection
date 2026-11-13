"""Protocol v5 scorer additions (docs/designs/v5-detection-first.md sections 4.2, 4.3, 4.6, 6, 10; configs/v5_detection.yaml `claims`). CPU only, no model.

Built on eval/det_score.py (det-v1 matching, 101-point AP, paired 10 s block bootstrap) and eval/strata_score.py (outcome words, the S1-S4 mean, the
minimum-cell rule). What v5 adds:
  * guards: the config sha256 must be the registered one; the v4 strata constants (margin, sensitivities, motion eligibility) are loaded from
    configs/v4_strata.yaml with an assert that configs/v5_detection.yaml agrees; a label set must be frozen and verify (detect.gt_build.verify). Its version
    and MANIFEST sha256 go with every number. `provisional:*` working labels need --allow-provisional (configs/v5_detection.yaml provisional_allowed: false),
    and every output is then marked provisional (the outcome recomputed at the freeze supersedes it).
  * the cell rule (4.2): delta = AP(a) - AP(b), paired CI, outcome words at the margin (0.05) and its sensitivities, stated only if the same under S0-S3.
    Skill guard: a cell whose better column's AP (S0) is below the no-sensor prior's AP + 0.05 reads "no_skill", never "good enough".
  * D1 (clean): per fold, plus fifth's seed 1; the radar-not-used guard (neither fusion column's lower bound against C reaches 0.05 -> NOT DECIDED there);
    the GT-source companion (delta on OpenBox-origin and on VoxelNeXt-origin boxes; the other source's boxes become ignore regions, as Amendment A's
    motion strata; different outcomes -> "depends on the GT source"); the control rule for a KILL (C+R-GRT vs C+R-CFAR-1 must also be good enough and
    C+R-GRT-5 vs C+R-CFAR must not be GRT needed, on every fold; a control reading GRT needed -> "sweep-attributed").
  * D2: per family (night, rain, snow, smoke, mud) the delta averaged over S1-S4 (strata_score.paired_mean); PASS / KILL by the count of families with the
    same outcome on all three folds (>= 3 of 5).
  * D3: per row, delta_r = AP(C+R-GRT) - max(AP(R-GRT head), AP(C)), the max taken per bootstrap resample; row ok if the lower bound >= -0.05, worse if the upper
    bound < -0.05, under every scoring; PASS >= 19 ok rows on every fold, KILL >= 3 worse rows on every fold; the v4-style min is the sensitivity.
  * DiD_M (H_M, section 6): delta(moving) - delta(stopped) of four series under one set of weights; supported / contradicted / unresolved, only where the fold
    is eligible (unknown share <= 0.40 and both cells >= 40 counted boxes in >= 15 blocks), else descriptive. Never a claim. Library functions only: score()
    does not build the motion series yet, because they need the frozen motion-v5 labels (section 6.1).
  * nuScenes-style AP (sensitivity, no claim): the mean over centre-distance thresholds {0.5, 1, 2, 4} m (footprint distance for vehicles) of the 101-point
    AP with precision and recall below 0.1 clipped as nuScenes' calc_ap does (Caesar et al., CVPR 2020).
Detections come from sbev/forward_v5.py's det.npz (pre-NMS); each column's NMS radius is the one chosen on its validation rows (sbev.gate_v5.choose_nms).
Tests use synthetic series and synthetic det files only (tests/test_v5_score.py).
"""
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from eval import det_score as S  # noqa: E402
from eval import strata_score as ST  # noqa: E402

V5 = yaml.safe_load(open(REPO / "configs/v5_detection.yaml"))
CLAIMS = V5["claims"]
SCORINGS = tuple(CLAIMS["scorings"])
FAMILIES = ("night", "rain", "snow", "smoke", "mud")
GRT_NEEDED, GOOD_ENOUGH, UNRESOLVED, NO_SKILL = "grt_needed", "good_enough", "unresolved", "no_skill"
PASS, KILL, NOT_DECIDED = "PASS", "KILL", "NOT DECIDED"


# ----- guards -----

def check_config() -> str:
    """The v5 config's sha256; SystemExit unless it is the registered one."""
    from sbev.common_v5 import config_sha256
    from sbev.train_v5 import REGISTERED_CONFIG_SHA256
    h = config_sha256()
    if h != REGISTERED_CONFIG_SHA256:
        raise SystemExit(f"configs/v5_detection.yaml sha256 {h} is not the registered {REGISTERED_CONFIG_SHA256}")
    return h


def constants() -> dict:
    """Margin, sensitivities and motion eligibility from configs/v4_strata.yaml (its registered sha256 is checked by strata_score.strata()), asserting that
    configs/v5_detection.yaml states the same values."""
    st, sha = ST.strata()
    g, m, el = st["good_enough"], st["motion"], V5["motion"]["eligibility"]
    assert g["margin_ap"] == CLAIMS["margin_ap"], (g["margin_ap"], CLAIMS["margin_ap"])
    assert list(g["margin_ap_sensitivity"]) == list(CLAIMS["margin_ap_sensitivity"])
    assert m["unknown_share_max_for_outcome"] == el["unknown_share_max"]
    assert st["cell"]["min_boxes"] == el["min_boxes"] and st["cell"]["min_blocks"] == el["min_blocks"]
    return {"strata": st, "strata_sha256": sha, "margin": g["margin_ap"], "sensitivities": list(g["margin_ap_sensitivity"]),
            "skill_margin": CLAIMS["skill_guard_ap_above_prior"]}


def label_set(version: str, allow_provisional: bool = False) -> tuple:
    """-> (records, {version, manifest_sha256, provisional}). A frozen set must verify; provisional working labels need allow_provisional."""
    from detect.gt_build import ROOT, provisional_records, sha, verify
    if version.startswith("provisional:"):
        if not allow_provisional:
            raise SystemExit(f"{version}: working labels; configs/v5_detection.yaml provisional_allowed is false (pass --allow-provisional to label outputs PROVISIONAL)")
        return provisional_records(version.split(":", 1)[1]), {"version": version, "manifest_sha256": None, "provisional": True}
    bad = verify(version)
    if bad:
        raise SystemExit(f"label set {version} does not verify: {bad}")
    return json.load(open(ROOT / version / "boxes.json")), {"version": version, "manifest_sha256": sha(ROOT / version / "MANIFEST.json"), "provisional": False}


# ----- cells -----

def statement(per_scoring: dict, margin: float) -> tuple:
    """per_scoring {scoring: {diff, ci}} -> (statement, {scoring: outcome}); the statement holds only if every scoring agrees."""
    by = {sc: ST.outcome(v["ci"][0], v["ci"][1], margin) for sc, v in per_scoring.items()}
    return ST.stated(by), by


def compare(pairs_by_scoring: dict, W: np.ndarray, c: dict, prior_ap: float | None = None) -> dict:
    """pairs_by_scoring {scoring: [(A, B), ...]} (one pair, or one per severity) -> delta per scoring, the statement at the margin and its sensitivities,
    and the skill guard (prior_ap = the prior's AP on the same rows, S0)."""
    per = {sc: ST.paired_mean(p, W) for sc, p in pairs_by_scoring.items()}
    out = {"scorings": per}
    for name, mg in (("primary", c["margin"]), *((f"sens_{m}", m) for m in c["sensitivities"])):
        s, by = statement(per, mg)
        out[name] = {"margin": mg, "by_scoring": by, "statement": s}
    if prior_ap is not None:
        s0 = per[SCORINGS[0]]
        better = max(s0["a"], s0["b"])
        out["skill"] = {"better_ap": better, "prior_ap": prior_ap, "ok": bool(better >= prior_ap + c["skill_margin"])}
        if not out["skill"]["ok"]:
            for k in [k for k in out if k == "primary" or k.startswith("sens_")]:
                out[k]["statement"] = NO_SKILL
    return out


def radar_used(fusion_vs_c: dict, W: np.ndarray, c: dict) -> dict:
    """fusion_vs_c {column: {scoring: [(fusion, C)]}} for cr_grt and cr_cfar -> the radar-not-used guard: radar counts as used on the fold if, for some fusion
    column, the lower bound of AP(fusion) - AP(C) reaches the margin under every scoring."""
    used = {}
    for col, pairs in fusion_vs_c.items():
        per = {sc: ST.paired_mean(p, W) for sc, p in pairs.items()}
        used[col] = bool(all(v["ci"][0] >= c["margin"] for v in per.values()))
    return {"by_column": used, "radar_used": any(used.values())}


# ----- D1 -----

def d1_verdict(folds: dict, seed1_fifth: str | None, controls: dict) -> dict:
    """folds {fold: {"statement", "radar_used": bool, "gt_source": {"openbox": statement, "voxelnext": statement}}} (seed 0);
    seed1_fifth: fifth's seed-1 statement; controls {fold: {"vs_cfar_1": statement, "grt_5_vs_cfar": statement}} (folds where they ran).
    -> {verdict, reasons, per_fold}."""
    reasons, per = [], {}
    for f, v in folds.items():
        s = v["statement"]
        if not v["radar_used"]:
            s = NOT_DECIDED
            reasons.append(f"{f}: radar not used by the network")
        src = {k: x for k, x in (v.get("gt_source") or {}).items() if x != "n too small"}
        if len(set(src.values())) > 1:
            s = NOT_DECIDED
            reasons.append(f"{f}: depends on the GT source {src}")
        per[f] = s
    if seed1_fifth is None:
        reasons.append("fifth seed 1 missing")
    elif "fifth" in per and per["fifth"] != seed1_fifth:
        reasons.append(f"fifth seeds disagree: seed 0 {per['fifth']}, seed 1 {seed1_fifth}")
        per["fifth"] = NOT_DECIDED
    vals = set(per.values())
    complete = set(per) == set(V5["folds"]) and seed1_fifth is not None
    if complete and vals == {GRT_NEEDED} and seed1_fifth == GRT_NEEDED:
        return {"verdict": PASS, "reasons": reasons, "per_fold": per}
    if complete and vals == {GOOD_ENOUGH} and seed1_fifth == GOOD_ENOUGH:
        for f in per:
            cf = controls.get(f)
            if not cf or "vs_cfar_1" not in cf or "grt_5_vs_cfar" not in cf:
                reasons.append(f"{f}: equal-frame controls missing")
                continue
            if GRT_NEEDED in (cf["vs_cfar_1"], cf["grt_5_vs_cfar"]):
                reasons.append(f"{f}: sweep-attributed (a control reads GRT needed: {cf})")
            elif cf["vs_cfar_1"] != GOOD_ENOUGH:
                reasons.append(f"{f}: C+R-GRT vs C+R-CFAR-1 is {cf['vs_cfar_1']}, not good enough")
        if not reasons:
            return {"verdict": KILL, "reasons": [], "per_fold": per}
    if not complete:
        reasons.append("not every fold / seed scored")
    return {"verdict": NOT_DECIDED, "reasons": reasons or ["outcomes differ across folds or are unresolved"], "per_fold": per,
            "wording": "not resolved on the development folds"}


# ----- D2 -----

def d2_verdict(per_family: dict) -> dict:
    """per_family {family: {fold: statement}} (each the S1-S4 mean) -> PASS / KILL by the count of families with one outcome on all three folds."""
    folds = set(V5["folds"])
    need = sorted(f for f, v in per_family.items() if set(v) == folds and set(v.values()) == {GRT_NEEDED})
    good = sorted(f for f, v in per_family.items() if set(v) == folds and set(v.values()) == {GOOD_ENOUGH})
    k = 3
    verdict = PASS if len(need) >= k else KILL if len(good) >= k else NOT_DECIDED
    return {"verdict": verdict, "grt_needed_families": need, "good_enough_families": good, "families_scored": sorted(per_family)}


# ----- D3 -----

def d3_row(a_by_scoring: dict, r_by_scoring: dict, c_by_scoring: dict, W: np.ndarray, margin: float, rule: str = "max") -> dict:
    """One row: delta_r = AP(C+R-GRT) - max (or min) of AP(R-GRT head) and AP(C), per resample; ok / worse / neither, which must hold under every scoring."""
    pick = np.maximum if rule == "max" else np.minimum
    per = {}
    for sc in a_by_scoring:
        A, R, C = a_by_scoring[sc], r_by_scoring[sc], c_by_scoring[sc]
        d = np.array([A.value(w) - pick(R.value(w), C.value(w)) for w in W])
        point = A.value() - float(pick(R.value(), C.value()))
        lo, hi = S.ci(d)
        per[sc] = {"diff": point, "ci": [lo, hi], "ok": bool(lo >= -margin), "worse": bool(hi < -margin)}
    ok = all(v["ok"] for v in per.values())
    worse = all(v["worse"] for v in per.values())
    return {"scorings": per, "row": "ok" if ok else "worse" if worse else "neither"}


def d3_verdict(rows_by_fold: dict) -> dict:
    """rows_by_fold {fold: {row: "ok" | "worse" | "neither"}} -> PASS if >= 19 rows ok on every fold, KILL if >= 3 rows worse on every fold."""
    folds = set(V5["folds"])
    d = V5["claims"]["d3"]
    n_ok = {f: sum(v == "ok" for v in r.values()) for f, r in rows_by_fold.items()}
    n_worse = {f: sum(v == "worse" for v in r.values()) for f, r in rows_by_fold.items()}
    complete = set(rows_by_fold) == folds and all(len(r) == d["rows"] for r in rows_by_fold.values())
    if complete and all(n >= 19 for n in n_ok.values()):
        verdict = PASS
    elif complete and all(n >= 3 for n in n_worse.values()):
        verdict = KILL
    else:
        verdict = NOT_DECIDED
    return {"verdict": verdict, "ok_rows": n_ok, "worse_rows": n_worse, "complete": complete}


# ----- DiD_M -----

def did_m(grt: dict, cfar: dict, W: np.ndarray, eligible: bool) -> dict:
    """grt / cfar {"moving": Series, "stopped": Series} under one set of weights -> DiD_M = delta(moving) - delta(stopped) with its CI; outcome words only
    where eligible, else descriptive. Never a claim."""
    d = np.array([(grt["moving"].value(w) - cfar["moving"].value(w)) - (grt["stopped"].value(w) - cfar["stopped"].value(w)) for w in W])
    point = (grt["moving"].value() - cfar["moving"].value()) - (grt["stopped"].value() - cfar["stopped"].value())
    lo, hi = S.ci(d)
    words = ("supported" if hi < 0 else "contradicted" if lo > 0 else "unresolved") if eligible else "descriptive"
    return {"did_m": point, "ci": [lo, hi], "words": words, "eligible": eligible, "claim": False}


def motion_eligible(unknown: int, total: int, support_moving: tuple, support_stopped: tuple, c: dict) -> bool:
    st = c["strata"]
    return not ST.unknown_share_gate(unknown, total, st) and not ST.too_small(*support_moving, st["cell"]) and not ST.too_small(*support_stopped, st["cell"])


# ----- nuScenes-style AP (sensitivity) -----

def nuscenes_ap_of(series: "S.Series", min_recall: float = 0.1, min_precision: float = 0.1) -> float:
    """nuScenes calc_ap on the 101-point interpolated precision of a Series: precision at recall levels 0, 0.01, ..., 1 (det-v1's envelope), drop levels up to
    min_recall, subtract min_precision, clip at 0, mean / (1 - min_precision)."""
    sc, tp = series.sc, series.tp
    n_t = float(series.nt.sum())
    ctp = np.cumsum(tp.astype(float))
    rec = ctp / max(n_t, 1e-9)
    prec = ctp / np.maximum(np.arange(1, len(tp) + 1), 1e-9)
    env = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    levels = np.linspace(0, 1, 101)
    p = np.array([env[i] if (i := np.searchsorted(rec, lv)) < len(env) else 0.0 for lv in levels])
    p = p[int(round(100 * min_recall)) + 1:] - min_precision
    p[p < 0] = 0
    return float(np.mean(p) / (1 - min_precision))


def nuscenes_ap(frames: list, truth: dict, blocks: dict, nb: int, group: str, bucket: str = "near") -> dict:
    """frames [(trace, row, dets after NMS)] -> {threshold: AP, "mean": mean}; thresholds of configs/v5_detection.yaml (vehicle: footprint distance)."""
    th = V5["nuscenes_style_ap_sensitivity"]["thresholds_m"]
    clip = V5["nuscenes_style_ap_sensitivity"]["clip_below"]
    out = {}
    for d in th:
        ser = S.Series(nb)
        for t, r, ds in frames:
            m = S.match_frame(ds, truth[(t, r)], bucket, radius={g: d for g in S.GROUPS})
            ser.add(m[group], m["n"][group], blocks[(t, r)], (t, r))
        out[d] = nuscenes_ap_of(ser.freeze(), clip, clip)
    out["mean"] = float(np.mean([out[d] for d in th]))
    return out


# ----- detections -----

def with_box(dets: list) -> list:
    """det.npz (group, score, x, y) -> det_score's 7-tuple (box size unused by the matcher for detections)."""
    return [(g, s, x, y, 0.5, 0.5, 0.0) for g, s, x, y in dets]


def frames_of(column: str, seed: int, row: str, keys: list, radius: dict) -> list:
    """[(trace, row index, dets after NMS)] for every (trace, row) of keys, from sbev/forward_v5.py's det.npz; refuses a key the file does not hold."""
    from sbev.det_decode import load_det
    from sbev.forward_v5 import det_path
    by_trace, out = {}, []
    for t, r in keys:
        if t not in by_trace:
            p = det_path(column, seed, row, t)
            if not p.exists():
                raise SystemExit(f"{p}: no detections")
            by_trace[t] = load_det(p)
        if r not in by_trace[t]:
            raise SystemExit(f"{det_path(column, seed, row, t)}: row {r} missing")
        out.append((t, r, S.nms(with_box(by_trace[t][r]), radius)))
    return out


def series_for(frames: list, truth: dict, blocks: dict, nb: int, group: str = "vru", bucket: str = "near") -> "S.Series":
    from eval.det_rescore import series_of
    return series_of(frames, truth, blocks, nb, bucket)[group]


def provenance(labels: dict, c: dict) -> dict:
    from sbev.common_v5 import code_hashes_v5, fingerprint
    return {"config_sha256": check_config(), "labels": labels, "strata_sha256": c["strata_sha256"], "fingerprint_v5": fingerprint(code_hashes_v5()),
            "provisional": labels["provisional"]}


# ----- the fold pipeline (reads labels and det.npz; tests drive it with synthetic files only) -----

class Fold:
    """One fold's test rows, truths per (scoring, GT-source filter), blocks, bootstrap weights, the per-column NMS radius chosen on validation, and the prior."""

    def __init__(self, fold: str, recs: list, version: str, rows: dict | None = None, blocks: dict | None = None, nms: dict | None = None,
                 prior_dets: list | None = None) -> None:
        from sbev.gate_v5 import FOLD_TRACES
        self.fold, self.version, self.traces = fold, version, FOLD_TRACES[fold]
        self.recs = [b for b in recs if b["trace"] in self.traces]
        if rows is None:
            from detect.gt_candidates import label_rows_with_teacher
            rows = {t: [int(r) for r in label_rows_with_teacher(t)[0]] for t in self.traces}
        self.rows = rows
        self.keys = [(t, r) for t in self.traces for r in rows.get(t, [])]
        if blocks is None:
            from eval.det_rescore import frame_blocks
            blocks = frame_blocks(self.keys, self.traces)
        self.blocks, self.nb = blocks, max(blocks.values()) + 1
        self.W = S.boot_weights(self.nb)
        self._nms, self._prior, self._truth, self._ser, self._val = nms or {}, prior_dets, {}, {}, None

    def truth(self, scoring: str, source: str | None = None) -> dict:
        """source: None = every box; "openbox" / "voxelnext" = only that origin's boxes counted, the other's turned into ignore regions (as motion strata)."""
        from detect.gt_build import truth_from_records
        k = (scoring, source)
        if k not in self._truth:
            demote = None if source is None else (lambda b, s=source: b["source"] != s)
            self._truth[k] = truth_from_records(self.recs, scoring, self.rows, demote)
        return self._truth[k]

    def nms(self, column: str, seed: int) -> dict:
        if (column, seed) not in self._nms:
            from sbev.gate_v5 import choose_nms, val_dets, val_truth
            if self._val is None:
                self._val = val_truth(self.fold, self.version)          # once per fold
            self._nms[(column, seed)] = choose_nms(val_dets(column, seed, self.fold), *self._val)
        return self._nms[(column, seed)]

    def has(self, column: str, seed: int, row: str) -> bool:
        """The column's test detections of `row` exist, and so do its validation detections (needed to choose its NMS radius) unless that is set already."""
        from sbev.forward_v5 import det_path
        test = all(det_path(column, seed, row, t).exists() for t in self.traces if self.rows.get(t))
        if not test or (column, seed) in self._nms:
            return test
        from sbev.gate_v5 import val_rows_v5
        return all(det_path(column, seed, "val_clean", t).exists() for t in val_rows_v5(self.fold))

    def frames(self, column: str, seed: int, row: str) -> list:
        return frames_of(column, seed, row, self.keys, self.nms(column, seed))

    def series(self, column: str, seed: int, row: str, scoring: str, group: str = "vru", bucket: str = "near", source: str | None = None) -> "S.Series":
        k = (column, seed, row, scoring, group, bucket, source)
        if k not in self._ser:
            frames = self.frames(column, seed, row)
            self._ser[k] = series_for(frames, self.truth(scoring, source), self.blocks, self.nb, group, bucket)
        return self._ser[k]

    def prior_ap(self, group: str = "vru", bucket: str = "near") -> float:
        if self._prior is None:
            from detect import prior_detector as PD
            from sbev.gate_v5 import prior
            self._prior = PD.detections(PD.counts(self.fold), prior(self.fold, self.version)["k"])
        frames = [(t, r, self._prior) for t, r in self.keys]
        return series_for(frames, self.truth(SCORINGS[0]), self.blocks, self.nb, group, bucket).value()

    def cell(self, a: tuple, b: tuple, rows: list, c: dict, group: str = "vru", bucket: str = "near", source: str | None = None, skill: bool = True) -> dict:
        """a, b = (column, seed); rows: one row, or the S1-S4 rows of a family (paired_mean over them)."""
        pairs = {sc: [(self.series(*a, r, sc, group, bucket, source), self.series(*b, r, sc, group, bucket, source)) for r in rows] for sc in SCORINGS}
        return compare(pairs, self.W, c, self.prior_ap(group, bucket) if skill else None)


def score(version: str, allow_provisional: bool = False, folds: dict | None = None) -> dict:
    """D1-D3 (VRU near) and the class x distance cells (clean, descriptive) on every fold; folds: {fold: Fold} (tests), else built from the label set."""
    from sbev.common import ROWS21
    c = constants()
    recs, labels = label_set(version, allow_provisional)
    folds = folds or {f: Fold(f, recs, version) for f in V5["folds"]}
    out = {"provenance": provenance(labels, c), "d1": {}, "d2": {}, "d3": {}, "table_a": {}}
    d1_folds, controls, seed1 = {}, {}, None
    for f, F in folds.items():
        cell = F.cell(("cr_grt", 0), ("cr_cfar", 0), ["clean"], c)
        used = radar_used({col: {sc: [(F.series(col, 0, "clean", sc), F.series("c", 0, "clean", sc))] for sc in SCORINGS} for col in ("cr_grt", "cr_cfar")}, F.W, c)
        src = {}
        for s_ in ("openbox", "voxelnext"):           # a source with fewer than the minimum cell (Amendment A: 40 boxes in 15 blocks) is not compared
            sup = ST.cell_support(F.truth(SCORINGS[0], s_), F.blocks, "vru", "near")
            src[s_] = "n too small" if ST.too_small(*sup, c["strata"]["cell"]) else \
                F.cell(("cr_grt", 0), ("cr_cfar", 0), ["clean"], c, source=s_, skill=False)["primary"]["statement"]
        d1_folds[f] = {"statement": cell["primary"]["statement"], "radar_used": used["radar_used"], "gt_source": src}
        out["d1"][f] = {"cell": cell, "radar_used": used, "gt_source": src}
        if f == "fifth" and F.has("cr_grt", 1, "clean") and F.has("cr_cfar", 1, "clean"):
            s1 = F.cell(("cr_grt", 1), ("cr_cfar", 1), ["clean"], c)
            seed1 = s1["primary"]["statement"]
            out["d1"]["fifth_seed1"] = s1
        ctl = {}
        if F.has("cr_cfar_1", 0, "clean"):
            ctl["vs_cfar_1"] = F.cell(("cr_grt", 0), ("cr_cfar_1", 0), ["clean"], c)["primary"]["statement"]
        if F.has("cr_grt_5", 0, "clean"):
            ctl["grt_5_vs_cfar"] = F.cell(("cr_grt_5", 0), ("cr_cfar", 0), ["clean"], c)["primary"]["statement"]
        if ctl:
            controls[f] = ctl
        out["d2"][f] = {fam: F.cell(("cr_grt", 0), ("cr_cfar", 0), [f"{fam}_s{k}" for k in (1, 2, 3, 4)], c) for fam in FAMILIES}
        out["table_a"][f] = {f"{g}_{bk}": F.cell(("cr_grt", 0), ("cr_cfar", 0), ["clean"], c, g, bk) for g in S.GROUPS for bk in ("near", "far")}
        out.setdefault("nuscenes_style", {})[f] = {col: {g: nuscenes_ap(F.frames(col, 0, "clean"), F.truth(SCORINGS[0]), F.blocks, F.nb, g)
                                                         for g in S.GROUPS} for col in ("c", "cr_grt", "cr_cfar")}      # sensitivity, no claim
        if F.has("r_grt", 0, "clean"):
            out["d3"][f] = {rule: {r: d3_row({sc: F.series("cr_grt", 0, r, sc) for sc in SCORINGS}, {sc: F.series("r_grt", 0, r, sc) for sc in SCORINGS},
                                             {sc: F.series("c", 0, r, sc) for sc in SCORINGS}, F.W, c["margin"], rule) for r in ROWS21} for rule in ("max", "min")}
    out["d1"]["verdict"] = d1_verdict(d1_folds, seed1, controls)
    out["d1"]["controls"] = controls
    out["d2"]["verdict"] = d2_verdict({fam: {f: out["d2"][f][fam]["primary"]["statement"] for f in folds} for fam in FAMILIES})
    if set(out["d3"]) == set(folds):
        out["d3"]["verdict"] = d3_verdict({f: {r: v["row"] for r, v in out["d3"][f]["max"].items()} for f in folds})
        out["d3"]["sensitivity_min"] = d3_verdict({f: {r: v["row"] for r, v in out["d3"][f]["min"].items()} for f in folds})
    else:
        out["d3"]["verdict"] = {"verdict": NOT_DECIDED, "reasons": ["R-GRT head detections (det/r_grt) missing on some fold"]}
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["score", "constants"])
    ap.add_argument("--version", default="det-gt-v1-dev")
    ap.add_argument("--allow-provisional", action="store_true")
    ap.add_argument("--out", help="JSON path")
    a = ap.parse_args()
    check_config()
    res = constants() if a.what == "constants" else score(a.version, a.allow_provisional)
    if a.what == "constants":
        res = {k: v for k, v in res.items() if k != "strata"}
    txt = json.dumps(res, indent=1, default=float)
    print(txt if a.what == "constants" else json.dumps({k: res[k]["verdict"] for k in ("d1", "d2", "d3")}, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()
