"""Results of the Simple-BEV pilot (docs/designs/simple-bev-baseline.md, "Report") -> docs/simple-bev-pilot-results.md and $SB/reports/sbev_report.md.

Every column is read from records, on the same frames (every 4th GT row of the fold's test traces): Simple-BEV from the pilot store, CAPRA, GRLF,
U-Net and R (GRT) from the formal v3.1 store, read only. One formal cell is recomputed here and compared with the formal report's long.csv, so
the two reads agree. Paired CIs: 10 s block bootstrap, 2,000 resamples, as protocol v3.1 item 7.

  SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=$SB python -m sbev.report
"""
import csv
import json
import time
from pathlib import Path

import numpy as np

from iq1m_paths import DATA
from scoreboard.defs import FOLDS, SCEN
from scoreboard.load import records
from sbev.common import COLUMNS, NC_DERIVED, sb_root

REPO = Path(__file__).resolve().parents[1]
FORMAL = DATA / "scoreboard_v31"
TIERS = {"0 clean": ["clean"],
         "1 seen S2-S3": [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (2, 3)] + ["lsector_s2", "lsector_s3", "lidar_dropout"],
         "2 unseen S1 / S4": [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (1, 4)] + ["lsector_s1", "lsector_s4", "smokeplume_s4", "night4_lsector3"],
         "3 unseen simulator": ["hsmoke_s2", "hsmoke_s3", "hsmoke_s4"]}     # = scoreboard/v31_report.TIERS (a test checks)
FORMAL_COLS = {"raa_rc": "CAPRA (R+C)", "ralf": "GRLF (R+C)", "unet": "U-Net (R+C)", "grt": "R (GRT)"}
PRE_V32 = ("rain", "snow", "mud")


def pre_v32(row: str) -> bool:
    """The row's radar input is degraded by rain, snow or mud: pre-v3.2 radar degradation (eng/radar-v32 fixes a noise-floor bug)."""
    return SCEN[row]["radar"].startswith(PRE_V32)


def stride_rows(fold: str) -> dict:
    stride = int(json.load(open(sb_root() / "plan.json"))["stride"])
    return {t: np.arange(0, len(np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")), stride) for t in FOLDS[fold]}


def series(col: str, row: str, fold: str, op: str, frames: dict, field: str = "chamfer_m") -> tuple[np.ndarray, np.ndarray]:
    """(per-frame values, timestamps) of a column on a row, on `frames` (trace -> GT rows), pooled in trace order."""
    vals, ts = [], []
    for t in FOLDS[fold]:
        if col in FORMAL_COLS:
            method, mode, root = col, (None if col == "grt" else "CR"), FORMAL
        else:
            method, mode, root = col, "CR", sb_root()
        df = records(method, mode, row, fold, 0 if col != "grt" else None, split="test", op=op, trace=t, columns=["chamfer_m", "f05"], root=root)
        df = df[df["frame"].isin(frames[t])].sort_values("frame")
        if len(df) != len(frames[t]):
            raise SystemExit(f"{col} {row} {t} {op}: {len(df)} of {len(frames[t])} frames")
        vals.append(df[field].to_numpy(np.float64))
        ts.append(df["ts"].to_numpy(np.float64))
    return np.concatenate(vals), np.concatenate(ts)


def boot():
    from scripts.protocol_v3_report import blocks, boot_means, ci, resample_weights
    return blocks, boot_means, ci, resample_weights


def headline(cols: list, fold: str, op: str, frames: dict) -> tuple[list, dict]:
    out = [f"| column | " + " | ".join(TIERS) + " |", "|---|" + "---|" * len(TIERS)]
    per_row = {}
    for c in cols:
        cells = []
        for rows in TIERS.values():
            cd = [series(c, r, fold, op, frames)[0].mean() for r in rows]
            f = [series(c, r, fold, op, frames, "f05")[0].mean() for r in rows]
            per_row.update({(c, r): (x, y) for r, x, y in zip(rows, cd, f)})
            cells.append(f"{np.mean(cd):.3f} / {max(cd):.3f}; {np.mean(f):.3f} / {min(f):.3f}")
        out.append(f"| {label(c)} | " + " | ".join(cells) + " |")
    return out, per_row


def label(c: str) -> str:
    return FORMAL_COLS.get(c) or COLUMNS[c]


def paired(a: str, b: str, fold: str, op: str, frames: dict) -> list:
    """Per tier: Δ row mean (a − b) and Δ worst row (worst of a − worst of b), each with a paired block-bootstrap 95 % CI."""
    blocks, boot_means, ci, resample_weights = boot()
    out = []
    for tier, rows in TIERS.items():
        va = [series(a, r, fold, op, frames) for r in rows]
        vb = [series(b, r, fold, op, frames)[0] for r in rows]
        ts = va[0][1]
        bid, nb = blocks({"all": ts}) if len(FOLDS[fold]) == 1 else _blocks_multi(ts, frames)
        W = resample_weights(nb)
        bm = boot_means(np.stack([x[0] for x in va] + vb), bid, W)     # [NB, 2k]
        k = len(rows)
        d_mean = bm[:, :k].mean(1) - bm[:, k:].mean(1)
        d_worst = bm[:, :k].max(1) - bm[:, k:].max(1)
        pa, pb = np.array([x[0].mean() for x in va]), np.array([x.mean() for x in vb])
        out.append((tier, pa.mean() - pb.mean(), *ci(d_mean), pa.max() - pb.max(), *ci(d_worst)))
    return out


def _blocks_multi(ts, frames):
    from scripts.protocol_v3_report import blocks
    n = [len(v) for v in frames.values()]
    parts = np.split(ts, np.cumsum(n)[:-1])
    return blocks({t: p for t, p in zip(frames, parts)})


def completeness(cols: list, fold: str, frames: dict) -> list:
    """Every Simple-BEV column: 31 rows on every frame at cd_min and F-max, and the records' thresholds equal opoints.json."""
    from scoreboard.load import record_path
    op = json.load(open(sb_root() / "opoints.json"))
    out = []
    for c in cols:
        bad = [f"{r} {t} {w}" for w in ("cdmin", "fmax") for r in SCEN for t in FOLDS[fold]
               if not set(frames[t].tolist()) <= set(np.load(record_path(c, "CR", r, fold, 0, t, "test", w, sb_root()))["row"].tolist())]
        e = op[fold]["s0"][f"{c}_CR"]
        out.append(f"{c}: {len(SCEN)} rows x {sum(len(v) for v in frames.values())} frames at cd_min ({e['cdmin']}) and F-max ({e['fmax']}): "
                   + ("present" if not bad else f"MISSING {bad[:5]}") + ("; cd_min on the grid edge" if e.get("cdmin_edge") else ""))
    # the records' thresholds: record_task stores them in the manifest config; check against opoints
    man = [json.loads(x) for f in (sb_root() / "manifest").glob("*.jsonl") for x in f.read_text().splitlines()]
    bad = [m["path"] for m in man if m["kind"] == "records" and m["config"].get("column", "").removesuffix("_CR") in cols and m["config"].get("split") == "test"
           and m["config"]["threshold"] != op[m["config"]["fold"]]["s0"][m["config"]["column"]][m["config"]["op"]]]
    out.append(f"records whose threshold differs from opoints.json: {len(bad)}")
    return out


def formal_agrees(fold: str, frames: dict) -> str:
    """U-Net (R+C) clean at cd_min and R (GRT) clean at cd_min, recomputed from records, against the formal long.csv."""
    rows = list(csv.DictReader(open(FORMAL / "reports/long.csv")))
    out = []
    for method, mode in (("unet", "CR"), ("grt", "")):
        want = [r for r in rows if r["method"] == method and r["mode"] == mode and r["row"] == "clean" and r["fold"] == fold and r["seed"] in ("0", "") and r["op"] == "cdmin"]
        got = series(method, "clean", fold, "cdmin", frames)[0].mean()
        if not want:
            out.append(f"{method}: no long.csv cell")
            continue
        w = float(want[0]["cd"])
        out.append(f"{method} clean cd_min: {got:.4f} here, {w:.4f} in long.csv ({'equal' if abs(got - w) < 1e-6 else 'DIFFERENT'})")
    return "; ".join(out)


def main() -> None:
    fold = "fifth"
    frames = stride_rows(fold)
    op = json.load(open(sb_root() / "opoints.json"))[fold]["s0"]
    present = [c for c in COLUMNS if f"{c}_CR" in op]
    sel = {}
    for radar in ("grt", "cfar"):
        cand = [c for c in (f"sbev_{radar}", f"sbev_{radar}_nus") if c in present]
        if cand:
            vcd = {c: min(op[f"{c}_CR"]["mean_cd_by_thr"]) for c in cand}
            sel[radar] = (min(vcd, key=vcd.get), vcd)
    headline_cols = [sel[r][0] for r in ("grt", "cfar") if r in sel]
    other = [c for c in present if c not in headline_cols]
    from scoreboard import store
    gpu_h = store.gpu_hours()
    L = ["# Simple-BEV pilot: results (fold fifth, seed 0)\n",
         f"Measurements only, generated by `sbev/report.py` on {time.strftime('%Y-%m-%d %H:%M')}. Design: `docs/designs/simple-bev-baseline.md`. "
         "Simple-BEV columns come from the pilot store `$IQ1M_DATA/scoreboard_v31_sbev`; CAPRA, GRLF, U-Net and R (GRT) from the formal v3.1 store, read only. "
         f"Every cell is on the same {sum(len(v) for v in frames.values())} frames (every 4th GT row of `outdoor/fifth`). Claim gate unchanged; nothing here is a claim.\n",
         f"GPU-h used (pilot ledger, wall time × 1 GPU, failed steps included): **{gpu_h:.1f}** of 30.\n",
         "## Init chosen on validation (rule written before any score)\n",
         "| radar | init | mean validation Chamfer at its `cd_min` (m) | chosen |", "|---|---|---:|---|"]
    for radar, (c, vcd) in sel.items():
        for k, v in vcd.items():
            L.append(f"| {radar} | {'nuScenes (NC)' if k in NC_DERIVED else 'ImageNet'} | {v:.3f} | {'yes' if k == c else ''} |")
    for op_name, title in (("cdmin", "`cd_min` (read Chamfer here)"), ("fmax", "F-max (read F here)")):
        h, per_row = headline(headline_cols + ["raa_rc", "ralf", "unet"] + (["grt"] if op_name == "cdmin" else []) + other, fold, op_name, frames)
        L += [f"\n## Headline at {title}: Chamfer (m) row mean / worst row; F@0.5 row mean / worst row\n"] + h
        if op_name == "cdmin":
            cd_rows = per_row
    L += ["\nR (GRT) is at its own `cd_min` from the formal store. Rows 1–2 include rain, snow and mud rows whose radar uses the **pre-v3.2 radar** degradation (marked by row below)."]
    L += ["\n## Paired differences at `cd_min` (Chamfer, m; negative = first column better), 95 % CI, 10 s blocks\n",
          "| pair | tier | Δ row mean | CI | Δ worst row | CI |", "|---|---|---:|---|---:|---|"]
    pairs = []
    if "grt" in sel and "cfar" in sel:
        pairs.append((sel["grt"][0], sel["cfar"][0]))
    for c in headline_cols:
        pairs += [("raa_rc", c), ("ralf", c)]
    for a, b in pairs:
        for tier, dm, lo, hi, dw, wlo, whi in paired(a, b, fold, "cdmin", frames):
            L.append(f"| {label(a)} − {label(b)} | {tier} | {dm:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {dw:+.3f} | [{wlo:+.3f}, {whi:+.3f}] |")
    cols = headline_cols + ["raa_rc", "ralf", "unet", "grt"] + other
    L += ["\n## By row at `cd_min`: Chamfer mean (m)\n", "| row | radar | " + " | ".join(label(c) for c in cols) + " |", "|---|---|" + "---:|" * len(cols)]
    for r in SCEN:
        L.append(f"| {r} | {SCEN[r]['radar']}{' (pre-v3.2 radar)' if pre_v32(r) else ''} | " + " | ".join(f"{cd_rows[(c, r)][0]:.3f}" for c in cols) + " |")
    L += ["\n## Checks\n", f"- Formal read: {formal_agrees(fold, frames)}."]
    L += [f"- {x}" for x in completeness(present, fold, frames)]
    L += ["\n## Caption\n",
          "Simple-BEV (Harley et al., ICRA 2023; code MIT, commit be46f0e, `Segnet` unmodified) on camnet's cylindrical image with an assumed identity camera–LiDAR extrinsic, "
          "the v3.1 loss, frames, sampler and 320,000 draws (= CAPRA (R+C)), final weights, one threshold per model chosen on validation (no R1: no camera-absent training). "
          "Asymmetries: CAPRA reads GRT's decoder tokens and camnet's map (camnet trained on clean images only); Simple-BEV A reads GRT's output map and learns its own lifting from degraded images; "
          "CAPRA has modality dropout, Simple-BEV none; CAPRA's and GRLF's recipes were iterated on these folds, Simple-BEV's was not tuned. "
          "nuScenes-init columns load weights trained on nuScenes (CC BY-NC-SA 4.0): not for the Oshkosh deliverable. One fold, one seed. "
          "Rows with rain, snow or mud radar use the pre-v3.2 radar degradation."]
    text = "\n".join(L) + "\n"
    (sb_root() / "reports").mkdir(parents=True, exist_ok=True)
    (sb_root() / "reports/sbev_report.md").write_text(text)
    (REPO / "docs/simple-bev-pilot-results.md").write_text(text)
    print(text[:3000], flush=True)
    print("SBEV REPORT WRITTEN", flush=True)


if __name__ == "__main__":
    main()
