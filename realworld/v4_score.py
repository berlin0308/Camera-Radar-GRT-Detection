"""Scores and pre-registered readouts of protocol v4 on the red-rover captures (docs/designs/v4-realworld.md). CPU. Run only after the design is merged.

  records   per-frame records (scoreboard.offline.record_task, the metric code of every v4 table) of every capture logit shard at the column's
            fold-fifth seed-0 `cd_min` from the FORMAL opoints.json (chosen on I/Q-1M clean validation frames; never re-picked here)
  report    tables and the verdicts of the pre-registered questions -> $SCOREBOARD_ROOT/reports/v4_realworld.{md,json}

Frames: the capture's test rows inside `primary` windows (realworld/segments.py: not indoor, not static, not tilted). Bootstrap: 10 s blocks
(scripts/protocol_v3_report.py: 2,000 resamples, seed 0), resampled within each condition; a night - day contrast resamples the two conditions
independently. Day = the three day captures pooled (blocks per capture), dusk and night = one capture each.

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=$CAPSTONE_ROOT/data_s4/realworld_v4/scoreboard_v4 \
    python realworld/v4_score.py records --segments <dir of realworld/segments.py output>
  ... python realworld/v4_score.py report --segments <dir>
  ... python realworld/v4_score.py f05 --segments <dir>      # F@0.5 paired differences + metric agreement, added after the readout (2026-11-11)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

RW_CFG = REPO / "configs/realworld_v4.yaml"
FOLD, SEED, MODE, OP = "fifth", 0, "CR", "cdmin"
MAIN = ("sbev_c", "rgrt", "sbev_cfar", "sbev_grt")
SECONDARY = ("sbev_grt_md", "sbev_ra", "sbev_cfar1")
KEY = {"sbev_c": "c-clean", "rgrt": "r-clean"}            # every other column: c-clean__r-clean


def key_of(col: str, row: str = "clean") -> str:
    if row == "camera_absent":
        return "c-none__r-clean"
    if row == "radar_absent":
        return "c-clean__r-none"
    if row in ("cpcal", "yawfix"):
        return f"r-{row}" if col == "rgrt" else f"c-clean__r-{row}"
    return KEY.get(col, "c-clean__r-clean")


# ----- pure statistics (tested in tests/test_realworld_v4.py) -----

SETS = ("primary", "sensitivity")
ROWS = ("clean", "camera_absent", "radar_absent", "cpcal", "yawfix")   # cpcal: GRT map moved by the CP calibration; yawfix: 10/29 mount sensitivity
COND_SEED = {"day": 0, "dusk": 1, "night": 2}      # one bootstrap stream per condition: a night - day contrast resamples them independently


def window_mask(seg: dict, which: str) -> np.ndarray:
    """primary: not indoor, static or tilted; sensitivity: not indoor (docs/designs/v4-realworld.md section 2)."""
    lab = seg["labels"]
    return np.asarray(lab["primary"], bool) if which == "primary" else ~np.asarray(lab["indoor"], bool)


def primary_mask(ts: np.ndarray, seg: dict, which: str = "primary") -> np.ndarray:
    """Rows whose 10 s window (from the capture's first radar frame) is in the set `which`."""
    k = np.floor((np.asarray(ts) - seg["t0_unix"]) / seg["window_s"]).astype(int)
    prim = window_mask(seg, which)
    return (k >= 0) & (k < len(prim)) & prim[np.clip(k, 0, len(prim) - 1)]


class Cond:
    """The kept frames of one condition (one or more captures), their 10 s blocks and one shared set of resampling weights."""

    def __init__(self, ts_by_trace: dict, seed: int) -> None:
        from scripts.protocol_v3_report import blocks, boot_means, resample_weights
        self.bid, nb = blocks(ts_by_trace)
        self.nblocks, self.n = nb, len(self.bid)
        self.W, self._bm = resample_weights(nb, seed), boot_means

    def boot(self, series: list) -> np.ndarray:
        """[k] per-frame vectors -> [NB, k] resampled means."""
        return self._bm(np.stack(series), self.bid, self.W)


def ci(x: np.ndarray) -> list:
    return [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]


def paired(c: Cond, a: np.ndarray, b: np.ndarray) -> dict:
    """mean(a - b) on the same frames with its block-bootstrap CI and the resampled values."""
    d = c.boot([a - b])[:, 0]
    return {"est": float(np.mean(a - b)), "ci": ci(d), "boot": d}


def c2_gap(c: Cond, fused: np.ndarray, cam: np.ndarray, rad: np.ndarray) -> dict:
    """Row-mean C2 criterion: mean(fused) - min(mean(C), mean(R-GRT)), resampled jointly."""
    m = c.boot([fused, cam, rad])
    d = m[:, 0] - np.minimum(m[:, 1], m[:, 2])
    return {"est": float(fused.mean() - min(cam.mean(), rad.mean())), "ci": ci(d), "boot": d}


def contrast(x: dict, y: dict) -> dict:
    """x - y for statistics of two independently resampled conditions (same number of resamples)."""
    return {"est": x["est"] - y["est"], "ci": ci(x["boot"] - y["boot"])}


def excludes_zero(s: dict, sign: int) -> bool:
    """CI entirely on the side of `sign` (+1: above 0, -1: below 0)."""
    lo, hi = s["ci"]
    return lo > 0 if sign > 0 else hi < 0


def verdict(night_camera_did: dict, night_grt_cfar: dict, grt_cfar_did: dict) -> dict:
    """The main readout (docs/designs/v4-realworld.md, section 5).
    reproduce:     camera DiD CI above 0 (the camera loses ground to R-GRT at night) AND night C+R-GRT - C+R-CFAR CI below 0 AND its night - day DiD CI below 0.
    not reproduce: any of the three CIs entirely on the opposite side of 0.
    unresolved:    everything else."""
    a = excludes_zero(night_camera_did, +1)
    b, c = excludes_zero(night_grt_cfar, -1), excludes_zero(grt_cfar_did, -1)
    if a and b and c:
        return {"verdict": "reproduce", "camera_drops": a, "grt_better_at_night": b, "grt_gain_grows": c}
    rev = excludes_zero(night_camera_did, -1) or excludes_zero(night_grt_cfar, +1) or excludes_zero(grt_cfar_did, +1)
    return {"verdict": "not reproduce" if rev else "unresolved", "camera_drops": a, "grt_better_at_night": b, "grt_gain_grows": c}


def phi_summary(c: Cond, e_c: np.ndarray, e_r: np.ndarray, e_f: np.ndarray, gap: float) -> dict:
    from sbev.controls import phi_stats
    s = phi_stats(e_c, e_r, e_f, gap)
    m = c.boot([s["phi"], s["keep"], s["above"]])
    r = m[:, 0] / np.where(m[:, 1] > 0, m[:, 1], np.nan)
    keep = s["keep"].sum()
    return {"mean_phi": float(s["phi"].sum() / keep) if keep else float("nan"), "ci": ci(r), "kept_share": float(s["keep"].mean()),
            "above_both_share": float(s["above"].sum() / keep) if keep else float("nan")}


def _plain(o):
    """numpy scalars (block counts, flags) -> Python, for json."""
    return o.item() if hasattr(o, "item") else str(o)


# ----- stages -----

def opoint(op: dict, col: str) -> float | None:
    """The column's fold-fifth seed-0 cd_min in the formal opoints, or None (a secondary column without one reads "not run")."""
    e = op.get(FOLD, {}).get(f"s{SEED}", {}).get(f"{col}_{MODE}")
    return None if e is None else float(e[OP])


def stage_records(opoints: Path, jobs: int) -> None:
    from scoreboard import offline
    op = json.load(open(opoints))
    tasks = []
    for fold, seed, col, key, name, f in offline.shards("realworld"):
        if fold != FOLD or seed != SEED:
            raise SystemExit(f"unexpected shard {fold} s{seed} {col}")
        base = col[: -len(MODE) - 1]
        thr = opoint(op, base)
        if thr is None:
            if base in MAIN:
                raise SystemExit(f"{base}: no fold {FOLD} s{SEED} operating point in {opoints}")
            print(f"{base}: no operating point yet: not run", flush=True)
            continue
        tasks.append(("realworld", fold, seed, col, key, name, str(f), OP, thr))
    offline.run(offline.record_task, tasks, jobs, "records realworld")


def load(col: str, trace: str, row: str = "clean"):
    from scoreboard.defs import ROOT
    from scoreboard.metrics import COLUMNS
    f = ROOT / "records/realworld" / FOLD / f"s{SEED}" / f"{col}_{MODE}__{OP}" / f"{key_of(col, row)}__{trace.replace('/', '_')}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {"cd": z["rec"][:, COLUMNS.index("chamfer_m")], "f": z["rec"][:, COLUMNS.index("f05")], "gt_cells": z["rec"][:, COLUMNS.index("cells_gt")],
            "ts": z["ts"], "row": z["row"]}


def condition_data(traces: list, seg_dir: Path, which: str, hashes: dict) -> tuple | None:
    """({(column, row, "cd" | "f" | "gt_cells"): per-frame values on the kept frames, captures pooled}, {trace: kept ts}), or None when no frame is kept."""
    data, ts = {}, {}
    for t in traces:
        f = seg_dir / f"{t.split('/')[-1]}.json"
        seg = json.load(open(f))
        hashes[t] = hashlib.sha256(f.read_bytes()).hexdigest()
        ref = load("sbev_c", t)
        if ref is None:
            raise SystemExit(f"{t}: no sbev_c records")
        keep = primary_mask(ref["ts"], seg, which)
        ts[t] = ref["ts"][keep]
        for col in MAIN + SECONDARY:
            for row in ROWS:
                d = load(col, t, row)
                if d is None:
                    continue
                assert np.array_equal(d["row"], ref["row"]), f"{col} {row} {t}: rows differ"
                for k in ("cd", "f", "gt_cells"):
                    data.setdefault((col, row, k), []).append(d[k][keep])
    data = {k: np.concatenate(v) for k, v in data.items() if len(v) == len(traces)}
    ts = {t: v for t, v in ts.items() if len(v)}
    return (data, ts) if ts else None


def condition_stats(traces: list, seg_dir: Path, which: str, seed: int, gap: float, hashes: dict) -> dict | None:
    got = condition_data(traces, seg_dir, which, hashes)
    if got is None:
        return None
    data, ts = got
    c = Cond(ts, seed)
    cd = lambda col, row="clean": data[(col, row, "cd")]
    s = {"frames": c.n, "blocks": c.nblocks, "gt_cells_mean": float(data[("sbev_c", "clean", "gt_cells")].mean())}
    for col in MAIN + SECONDARY:
        for row in ROWS:
            if (col, row, "cd") in data:
                m = c.boot([cd(col, row), data[(col, row, "f")]])
                s[f"{col}/{row}"] = {"cd": float(cd(col, row).mean()), "cd_ci": ci(m[:, 0]), "f05": float(data[(col, row, "f")].mean()), "f05_ci": ci(m[:, 1]),
                                     "boot": m[:, 0]}
    if all((col, "clean", "cd") in data for col in MAIN):
        s["camera_minus_radar"] = paired(c, cd("sbev_c"), cd("rgrt"))
        s["grt_minus_cfar"] = paired(c, cd("sbev_grt"), cd("sbev_cfar"))
        s["c2_grt"] = c2_gap(c, cd("sbev_grt"), cd("sbev_c"), cd("rgrt"))
        s["c2_cfar"] = c2_gap(c, cd("sbev_cfar"), cd("sbev_c"), cd("rgrt"))
        s["phi_grt"] = phi_summary(c, cd("sbev_c"), cd("rgrt"), cd("sbev_grt"), gap)
        s["phi_cfar"] = phi_summary(c, cd("sbev_c"), cd("rgrt"), cd("sbev_cfar"), gap)
        if ("rgrt", "yawfix", "cd") in data:
            s["camera_minus_radar_yawfix"] = paired(c, cd("sbev_c"), cd("rgrt", "yawfix"))
    return s


def stage_report(seg_dir: Path, opoints: Path) -> None:
    from scoreboard.defs import ROOT
    cfg = yaml.safe_load(open(RW_CFG))
    by_cond = {}
    for cap, cond in cfg["captures"].items():
        by_cond.setdefault(cond, []).append(f"realworld/{cap}")
    hashes = {}
    out = {"realworld_cfg_sha256": hashlib.sha256(RW_CFG.read_bytes()).hexdigest(), "opoints_sha256": hashlib.sha256(opoints.read_bytes()).hexdigest(), "segments": hashes}
    md = ["# Protocol v4 on the red-rover captures (results)", "", "Generated by `realworld/v4_score.py report`; design `docs/designs/v4-realworld.md`.", ""]
    strip = lambda v: {k: x for k, x in v.items() if k != "boot"} if isinstance(v, dict) else v
    for which in SETS:
        stats = {cond: s for cond, traces in by_cond.items()
                 if (s := condition_stats(traces, seg_dir, which, COND_SEED[cond], cfg["analysis"]["phi_gap_m"], hashes)) is not None}
        res = {"conditions": {k: {kk: strip(vv) for kk, vv in v.items()} for k, v in stats.items()}}
        if "night" in stats and "day" in stats and "camera_minus_radar" in stats["night"]:
            n, d = stats["night"], stats["day"]
            q = {"camera_did": contrast(n["camera_minus_radar"], d["camera_minus_radar"]), "night_grt_minus_cfar": strip(n["grt_minus_cfar"]),
                 "grt_cfar_did": contrast(n["grt_minus_cfar"], d["grt_minus_cfar"]), "rgrt_night_minus_day": contrast(n["rgrt/clean"] | {"est": n["rgrt/clean"]["cd"]},
                                                                                                                     d["rgrt/clean"] | {"est": d["rgrt/clean"]["cd"]})}
            q["main"] = verdict(q["camera_did"], n["grt_minus_cfar"], q["grt_cfar_did"])
            if "camera_minus_radar_yawfix" in d:      # mount sensitivity: day R-GRT on the yaw-matched map (configs/realworld_v4.yaml mount_check)
                q["camera_did_yawfix"] = contrast(n["camera_minus_radar"], d["camera_minus_radar_yawfix"])
                q["mount_sensitive"] = excludes_zero(q["camera_did_yawfix"], +1) != excludes_zero(q["camera_did"], +1)
            res["questions"] = q
        out[which] = res
        md += [f"# Window set: {which}", ""]
        for cond, s in res["conditions"].items():
            md += [f"## {cond}: {s['frames']} frames, {s['blocks']} blocks", "", "| column | row | Chamfer (m) [95% CI] | F@0.5 [95% CI] |", "|---|---|---:|---:|"]
            for k, v in s.items():
                if "/" in k:
                    md.append(f"| {k.split('/')[0]} | {k.split('/')[1]} | {v['cd']:.3f} [{v['cd_ci'][0]:.3f}, {v['cd_ci'][1]:.3f}] | {v['f05']:.3f} [{v['f05_ci'][0]:.3f}, {v['f05_ci'][1]:.3f}] |")
            md.append("")
        md += ["## Questions", "", "```", json.dumps(res.get("questions", "night or day missing"), indent=1, default=_plain), "```", ""]
    if "questions" in out["primary"] and "questions" in out["sensitivity"]:
        out["attitude_sensitive"] = out["primary"]["questions"]["main"]["verdict"] != out["sensitivity"]["questions"]["main"]["verdict"]
        md += [f"Verdict on primary windows: **{out['primary']['questions']['main']['verdict']}**; sensitivity set: {out['sensitivity']['questions']['main']['verdict']}"
               + (" (attitude-sensitive)" if out["attitude_sensitive"] else "")]
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "reports/v4_realworld.json", "w"), indent=1, default=_plain)
    (ROOT / "reports/v4_realworld.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ----- F@0.5 paired differences, added after the readout (2026-11-11) -----
# Po-Lin's request after Chamfer and F@0.5 appeared to disagree on the day means. Chamfer stays the registered primary; nothing below changes a verdict, and
# the registered report (stage `report`, reports/v4_realworld.{md,json}) is left as it was: this stage writes reports/v4_realworld_f05.{md,json}.

ADDED_F = "added after readout (2026-11-11)"
NAMES = {"sbev_grt": "C+R-GRT", "sbev_cfar": "C+R-CFAR", "rgrt": "R-GRT", "sbev_c": "C"}
F_PAIRS = {"grt_minus_cfar": ("sbev_grt", "sbev_cfar"), "rgrt_minus_c": ("rgrt", "sbev_c"), "grt_minus_rgrt": ("sbev_grt", "rgrt")}
AGREE_KINDS = ("agree", "disagree", "Chamfer only", "F only", "neither")


def favours(s: dict, higher_better: bool) -> int:
    """+1: the CI of (a - b) says a is better, -1: b is better, 0: the CI includes 0. Chamfer: lower is better; F@0.5: higher is better."""
    lo, hi = s["ci"]
    if not (lo > 0 or hi < 0):
        return 0
    return (1 if lo > 0 else -1) * (1 if higher_better else -1)


def agreement(cd: dict, f: dict) -> str:
    """Whether Chamfer and F@0.5 favour the same method (both statistics of a - b)."""
    c, g = favours(cd, False), favours(f, True)
    if c and g:
        return "agree" if c == g else "disagree"
    return "Chamfer only" if c else "F only" if g else "neither"


def pair_stats(c: Cond, data: dict) -> dict:
    """{pair: {"cd": paired a - b, "f": paired a - b}} on the clean row; both metrics on the same frames with the condition's one set of weights. Also
    C - R-GRT, the per-condition term of statistic A."""
    out = {}
    for name, (a, b) in {**F_PAIRS, "c_minus_rgrt": ("sbev_c", "rgrt")}.items():
        if all((col, "clean", "cd") in data for col in (a, b)):
            out[name] = {k: paired(c, data[(a, "clean", k)], data[(b, "clean", k)]) for k in ("cd", "f")}
    return out


def f05_questions(n: dict, d: dict) -> dict:
    """Statistics A, B, C of section 5 in both metrics: A = [C - R-GRT]_night - [C - R-GRT]_day, B = [C+R-GRT - C+R-CFAR]_night, C = B_night - B_day."""
    q = {"A": ("sbev_c", "rgrt", {k: contrast(n["c_minus_rgrt"][k], d["c_minus_rgrt"][k]) for k in ("cd", "f")}),
         "B": ("sbev_grt", "sbev_cfar", {k: {"est": n["grt_minus_cfar"][k]["est"], "ci": n["grt_minus_cfar"][k]["ci"]} for k in ("cd", "f")}),
         "C": ("sbev_grt", "sbev_cfar", {k: contrast(n["grt_minus_cfar"][k], d["grt_minus_cfar"][k]) for k in ("cd", "f")})}
    return {k: {"a": a, "b": b, **v, "agreement": agreement(v["cd"], v["f"])} for k, (a, b, v) in q.items()}


def fmt_stat(s: dict) -> str:
    return f"{s['est']:+.3f} [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}]"


def fmt_agree(cd: dict, f: dict, a: str, b: str) -> str:
    k, win = agreement(cd, f), {1: NAMES[a], -1: NAMES[b]}
    if k == "disagree":
        return f"**disagree** (Chamfer: {win[favours(cd, False)]}, F: {win[favours(f, True)]})"
    if k == "agree" or k == "Chamfer only":
        return f"{k} ({win[favours(cd, False)]})"
    return f"{k} ({win[favours(f, True)]})" if k == "F only" else k


def frozen_hashes(design: Path = REPO / "docs/designs/v4-realworld.md") -> dict:
    """{label file name: sha256} from section 11 of the design (the frozen window labels)."""
    import re
    sec = design.read_text().split("## 11.")[1]
    return {m.group(2): m.group(1) for m in re.finditer(r"^([0-9a-f]{64})\s+(\S+\.json)$", sec, re.M)}


STAT_TEXT = {"A": "A. camera DiD: [C - R-GRT]_night - [C - R-GRT]_day", "B": "B. [C+R-GRT - C+R-CFAR]_night", "C": "C. B_night - B_day"}


def stage_f05(seg_dir: Path) -> None:
    from scoreboard.defs import ROOT
    cfg = yaml.safe_load(open(RW_CFG))
    by_cond = {}
    for cap, cond in cfg["captures"].items():
        by_cond.setdefault(cond, []).append(f"realworld/{cap}")
    hashes = {}
    strip = lambda v: {k: x for k, x in v.items() if k != "boot"}
    out = {"label": ADDED_F, "realworld_cfg_sha256": hashlib.sha256(RW_CFG.read_bytes()).hexdigest(), "segments": hashes}
    md = [f"# Protocol v4 on the red-rover captures: F@0.5 paired differences ({ADDED_F})", "",
          "Generated by `realworld/v4_score.py f05` from the stored records; secondary, Chamfer stays the registered primary and no verdict reads this. "
          "Same frames, windows, 10 s blocks and resampling weights (per-condition seeds) as `report`. Sign convention: Chamfer lower is better, F@0.5 higher "
          "is better; every difference is a - b, so a negative Chamfer difference and a positive F difference both favour a. A and C are night - day "
          "contrasts of a - b: there, \"favours a\" means the night moves the pair toward a. Agreement: `agree` / `disagree` when both CIs exclude 0 and "
          "favour the same / opposite method; `Chamfer only` / `F only` when only that CI excludes 0; `neither` when both include 0.", ""]
    for which in SETS:
        res, cells = {"conditions": {}}, []
        per = {}
        for cond, traces in by_cond.items():
            got = condition_data(traces, seg_dir, which, hashes)
            if got is None:
                continue
            per[cond] = pair_stats(Cond(got[1], COND_SEED[cond]), got[0])
            res["conditions"][cond] = {p: {k: strip(v) for k, v in m.items()} for p, m in per[cond].items()}
        md += [f"## Window set: {which}", "", "| statistic / pair | condition | a - b, Chamfer (m) [95% CI] | a - b, F@0.5 [95% CI] | agreement |", "|---|---|---:|---:|---|"]
        if all(c in per and p in per[c] for c in ("night", "day") for p in ("c_minus_rgrt", "grt_minus_cfar")):
            res["questions"] = f05_questions(per["night"], per["day"])
            for k, v in res["questions"].items():
                md.append(f"| {STAT_TEXT[k]} | {'night' if k == 'B' else 'night - day'} | {fmt_stat(v['cd'])} | {fmt_stat(v['f'])} | {fmt_agree(v['cd'], v['f'], v['a'], v['b'])} |")
                cells.append((f"{k}", v["agreement"]))
        for cond in ("day", "dusk", "night"):
            for p, (a, b) in F_PAIRS.items():
                if cond in per and p in per[cond]:
                    m = per[cond][p]
                    md.append(f"| {NAMES[a]} - {NAMES[b]} | {cond} | {fmt_stat(m['cd'])} | {fmt_stat(m['f'])} | {fmt_agree(m['cd'], m['f'], a, b)} |")
                    cells.append((f"{cond} {NAMES[a]} - {NAMES[b]}", agreement(m["cd"], m["f"])))
        count = {k: sum(x == k for _, x in cells) for k in AGREE_KINDS}
        dis = [n for n, x in cells if x == "disagree"]
        res["agreement_counts"], res["disagree"] = count, dis
        md += ["", f"Agreement over the {len(cells)} cells above (A, B and C when night and day are both scored, plus each condition's pairs; B is also the night "
               "C+R-GRT - C+R-CFAR cell, so that statistic is counted twice): " + ", ".join(f"{k} {count[k]}" for k in AGREE_KINDS)
               + ". Disagree: " + (", ".join(dis) if dis else "none") + ".", ""]
        out[which] = res
    frozen = frozen_hashes()
    bad = sorted(t for t, h in hashes.items() if frozen.get(t.split("/")[-1] + ".json") != h)
    if bad:
        raise SystemExit(f"window labels differ from docs/designs/v4-realworld.md section 11: {bad}")
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "reports/v4_realworld_f05.json", "w"), indent=1, default=_plain)
    (ROOT / "reports/v4_realworld_f05.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    from iq1m_paths import SWEEP_DATA
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["records", "report", "f05"], help="f05: F@0.5 paired differences, added after the readout (2026-11-11)")
    ap.add_argument("--segments", type=Path, required=True, help="realworld/segments.py output folder (frozen with the design)")
    ap.add_argument("--opoints", type=Path, default=SWEEP_DATA / "scoreboard_v4/opoints.json", help="the FORMAL v4 operating points (read only)")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    from scoreboard.defs import PROFILE, ROOT
    if PROFILE != "v31" or ROOT.resolve() == (SWEEP_DATA / "scoreboard_v4").resolve():
        raise SystemExit("SCOREBOARD_PROFILE=v31 and SCOREBOARD_ROOT = the capture store are required")
    if a.stage == "records":
        import multiprocessing as mp
        mp.set_start_method("spawn", force=True)
        stage_records(a.opoints, a.jobs)
    elif a.stage == "report":
        stage_report(a.segments, a.opoints)
    else:
        stage_f05(a.segments)


if __name__ == "__main__":
    main()
