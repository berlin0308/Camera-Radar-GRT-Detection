"""Map-level audits from the stored prediction maps (handoff 10/14, CPU/GPU-scoring only, no training).

  oracle  per-cell oracle bound on the 16 claim-1 rows: every cell takes the GT value if any available mode has it,
          else C+R's value. Modes {C+R, R}, {C+R, R, C}, and {C+R, R, C+L+R} on LiDAR-degraded rows. Reported next
          to the per-frame oracle and C+R.                      -> results/sweep/percell_oracle_<trace>.md
  sector  claim-2 audit on the 14 LiDAR-failure rows: C+L+R vs C+R per frame by the frame-level u_L (TAU_L), and
          per azimuth sector (8 sectors of 14 deg over the FOV) by the same two terms; the smoke plume's mixed u_L
          is built like the fusion loader builds the plume.     -> results/sweep/claim2_audit_<trace>.md
  prior   the constant map every blind sensor could output: mean GT occupancy over the fold's training traces,
          thresholded to the mean GT cell count; scored on the test trace next to the camera at night S1-S4, the
          radar, and the empty map.                             -> results/sweep/night_camera_audit_<trace>.md

  CUDA_VISIBLE_DEVICES=0 JAXTYPING_DISABLE=1 python eval/percell_oracle.py oracle --trace outdoor/fifth
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from augment.lidar_corrupt import sector_mask  # noqa: E402
from bev.lidar_clutter import FAR_M, R_MAX  # noqa: E402
from eval.availability import CACHE, FAR0, FOV, OBS0, TAU_L  # noqa: E402
from eval.chamfer_eval import fov_mask  # noqa: E402
from eval.polar_chamfer import PolarChamfer2D  # noqa: E402
from eval.selector import LROWS, ROWS16  # noqa: E402
from fusion.dev_split import dev_train_traces  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

_FOV = yaml.safe_load(open(REPO / "configs/fov.yaml"))
MASK = fov_mask(_FOV["az_min"], _FOV["az_max"])
BATCH = 128
LIDAR_ROWS = {f"{c}_s{l}" for c in ("rain", "snow", "smoke", "mud") for l in (1, 2, 3)}
N_SECTORS = 8


def packed(path: Path):
    return np.load(path, mmap_mode="r")


def unpack(mm, i: int, n: int) -> np.ndarray:
    return np.unpackbits(np.asarray(mm[i:i + n]), axis=-1, count=256).astype(bool)


def map_path(kind: str, spec: dict, run: str, row: str, trace: str) -> Path:
    if kind in ("CR", "CLR"):
        return DATA / "cache/fusion_bev" / run / row / kind / trace / "occ.npy"
    if kind == "R":
        return DATA / "cache/radar_bev" / f"t_{spec['radar']}" / trace / "occ.npy"
    return DATA / "cache/camera_bev" / spec["camera"] / trace / "occ.npy"


def stored(name: str, trace: str) -> np.ndarray | None:
    f = DATA / "results/chamfer" / name / trace / "metrics.npz"
    return np.load(f)["chamfer_m"] if f.exists() else None


class Scorer:
    def __init__(self, device: str) -> None:
        self.metric, self.device = PolarChamfer2D(mode="chamfer"), device

    def __call__(self, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        p, g = pred.copy(), gt.copy()
        p[:, ~MASK] = False
        g[:, ~MASK] = False
        return self.metric(torch.from_numpy(p).to(self.device), torch.from_numpy(g).to(self.device)).cpu().numpy()


def score_rows(trace: str, gt_mm, srcs: dict[str, Path], compose, scorer: Scorer, extra=None) -> dict[str, np.ndarray]:
    """Per-frame Chamfer (bins) of every map `compose` returns, over the whole trace in batches."""
    mms = {k: packed(v) for k, v in srcs.items()}
    n = len(np.load(srcs[next(iter(srcs))].parent / "ts.npy"))
    out: dict[str, list] = {}
    for i in range(0, n, BATCH):
        b = min(BATCH, n - i)
        gt = unpack(gt_mm, i, b)
        maps = {k: unpack(mm, i, b) for k, mm in mms.items()}
        for name, m in compose(maps, gt, i, b, extra).items():
            out.setdefault(name, []).append(scorer(m, gt))
    return {k: np.concatenate(v) for k, v in out.items()}


def scen(config: str) -> dict:
    c = yaml.safe_load(open(REPO / config))
    return c.get("scenarios", {}) | c.get("eval_scenarios", {})


def cmd_oracle(args, scorer, res) -> None:
    specs, trace, run = scen(args.config), args.trace, args.run
    gt_mm = packed(DATA / "cache/lidar_bev/clean" / trace / "occ.npy")
    rows = [f"| row | C+R | per-frame oracle {{C+R, R}} | per-cell {{C+R, R}} | per-frame {{C+R, R, C}} | per-cell {{C+R, R, C}} | per-cell + C+L+R (LiDAR rows) |", "|---|---|---|---|---|---|---|"]
    agg: dict[str, list] = {}
    for r in ROWS16:
        sp = specs[r]
        srcs = {"CR": map_path("CR", sp, run, r, trace), "R": map_path("R", sp, run, r, trace), "C": map_path("C", sp, run, r, trace)}
        if r in LIDAR_ROWS:
            srcs["CLR"] = map_path("CLR", sp, run, r, trace)

        def compose(m, gt, i, b, _):
            o = {"cr": m["CR"], "cell2": np.where(m["R"] == gt, gt, m["CR"]), "cell3": np.where((m["R"] == gt) | (m["C"] == gt), gt, m["CR"])}
            if "CLR" in m:
                o["cellL"] = np.where((m["R"] == gt) | (m["CLR"] == gt), gt, m["CR"])
            return o
        s = {k: v * res for k, v in score_rows(trace, gt_mm, srcs, compose, scorer).items()}
        f_cr, f_r, f_c = stored(f"fusion_{run}_{r}_CR", trace), stored(f"R_t_{sp['radar']}_fov56", trace), stored(f"C_{sp['camera']}_fov56", trace)
        frame2, frame3 = np.minimum(f_cr, f_r).mean(), np.minimum(np.minimum(f_cr, f_r), f_c).mean()
        vals = {"cr": s["cr"].mean(), "frame2": frame2, "cell2": s["cell2"].mean(), "frame3": frame3, "cell3": s["cell3"].mean(), "cellL": s["cellL"].mean() if "cellL" in s else np.nan}
        for k, v in vals.items():
            agg.setdefault(k, []).append(v)
        rows.append(f"| {r} | {vals['cr']:.3f} | {vals['frame2']:.3f} | **{vals['cell2']:.3f}** | {vals['frame3']:.3f} | **{vals['cell3']:.3f}** | " + (f"{vals['cellL']:.3f}" if r in LIDAR_ROWS else "—") + " |")
        print(rows[-1], flush=True)
    mean = {k: float(np.nanmean(v)) for k, v in agg.items()}
    rows.append(f"| **16-row mean** | {mean['cr']:.3f} | {mean['frame2']:.3f} | **{mean['cell2']:.3f}** | {mean['frame3']:.3f} | **{mean['cell3']:.3f}** | {mean['cellL']:.3f} (12 rows) |")
    head = [f"# Per-cell oracle bound, `{run}`, `{trace}` (16 claim-1 rows; Chamfer m, mean over frames)\n",
            "Per-cell oracle: a cell takes the GT value when any listed mode has it, else C+R's value (so it also keeps C+R's "
            "mistakes that no mode corrects). Per-frame oracle: the best listed mode per frame. The gap between the two is "
            "the headroom of per-cell selection over frame-level selection; the gap to C+R is the headroom of any selection.\n"]
    path = DATA / "results/sweep" / f"percell_oracle_{trace.replace('/', '_')}.md"
    path.write_text("\n".join(head + rows) + "\n")
    print("->", path)


def lidar_terms(spec: dict, trace: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-column LiDAR terms [n, 256]: observability o (traversability / OBS0, clipped) and far reach f (1 if the
    column's farthest return is beyond FAR_M). The plume row mixes the plume variant's terms inside its moving
    sector, as the fusion loader mixes the maps. u_L = min(o, far fraction / FAR0): frame level over the FOV, or per
    sector over the sector's columns (same two terms, same constants)."""
    def terms(variant: str):
        if variant == "full_dropout":
            return np.zeros((n, 256), np.float32), np.zeros((n, 256), np.float32)
        d = CACHE / "lidar_bev" / variant / trace
        obs = np.load(d / "obs.npy", mmap_mode="r")
        o = np.clip(np.asarray(obs).astype(np.float32).mean(-1) / 255 / OBS0, 0, 1)
        c = np.asarray(np.load(d / "clutter.npy", mmap_mode="r"))
        f = (c[:, 2, :] / 255 * R_MAX > FAR_M).astype(np.float32)
        return o, f
    o, f = terms(spec["lidar"])
    mix = spec.get("mix")
    if mix and "lidar" in mix:
        d = DATA / "cache/lidar_bev/clean" / trace
        t = np.load(d / "lidar_ts.npy") if (d / "lidar_ts.npy").exists() else np.load(d / "ts.npy")
        o_in, f_in = terms(mix["lidar"])
        o, f = o.copy(), f.copy()
        for i in range(n):
            cols = sector_mask(float(t[i]), float(mix["sector_deg"])).reshape(256, 4).any(1)
            o[i, cols], f[i, cols] = o_in[i, cols], f_in[i, cols]
    return o, f


def u_over(o: np.ndarray, f: np.ndarray, cols) -> np.ndarray:
    """[n]: u_L over a set of columns = mean over the columns of min(o, far fraction of those columns / FAR0)."""
    far = np.clip(f[:, cols].mean(-1) / FAR0, 0, 1)
    return np.minimum(o[:, cols], far[:, None]).mean(-1)


def cmd_sector(args, scorer, res) -> None:
    trace = args.trace
    gt_mm = packed(DATA / "cache/lidar_bev/clean" / trace / "occ.npy")
    n = len(np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy"))
    own, hah = scen(args.config), scen(f"configs/fusion/{args.hahner}.yaml")
    rows_spec = [(r, own[r], args.run) for r in LROWS] + [(r, sp, args.hahner) for r, sp in hah.items()]
    fov_cols = np.arange(FOV.start, FOV.stop)
    sectors = np.array_split(fov_cols, N_SECTORS)
    out = [f"# Claim-2 audit, `{trace}`: C+L+R vs C+R by the LiDAR health signal u_L (frame level TAU_L = {TAU_L}; {N_SECTORS} azimuth sectors)\n",
           "u_L = mean over columns of min(observability / OBS0, far-reach fraction / FAR0), the far fraction taken over the same columns (FOV or sector). "
           "frame pick: C+L+R if the FOV-mean u_L >= TAU_L else C+R. sector pick: the same test per sector, maps composed per "
           "sector. per-cell oracle: GT wherever C+L+R or C+R has it, else C+R. Chamfer m, mean over frames.\n",
           "sector pick B: observability per sector, far term per frame (a wall in front of one sector is not clutter).\n",
           "| row | C+L+R | C+R | frame pick | sector pick | sector pick B | per-frame oracle | per-cell oracle | frames flagged | sectors flagged (A / B) | best pick − C+R |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r, sp, run in rows_spec:
        srcs = {"CLR": map_path("CLR", sp, run, r, trace), "CR": map_path("CR", sp, run, r, trace)}
        if not all(p.exists() for p in srcs.values()):
            print("skip", r, flush=True)
            continue
        o, f = lidar_terms(sp, trace, n)
        u_frame = u_over(o, f, FOV)                                                   # = eval/availability.frame_u
        u_sec = np.stack([u_over(o, f, s) for s in sectors], 1)                       # [n, 8], far term per sector
        far_frame = np.clip(f[:, FOV].mean(-1) / FAR0, 0, 1)
        u_sec_b = np.stack([np.minimum(o[:, s].mean(-1), far_frame) for s in sectors], 1)  # obs per sector, far per frame

        def compose(m, gt, i, b, _):
            fp = np.where((u_frame[i:i + b] >= TAU_L)[:, None, None], m["CLR"], m["CR"])
            spick, spick_b = m["CR"].copy(), m["CR"].copy()
            for k, s in enumerate(sectors):
                az = slice(s[0] * 4, (s[-1] + 1) * 4)
                ok, ok_b = u_sec[i:i + b, k] >= TAU_L, u_sec_b[i:i + b, k] >= TAU_L
                spick[ok, az] = m["CLR"][ok, az]
                spick_b[ok_b, az] = m["CLR"][ok_b, az]
            return {"clr": m["CLR"], "cr": m["CR"], "frame": fp, "sector": spick, "sector_b": spick_b, "cell": np.where(m["CLR"] == gt, gt, m["CR"])}
        s = {k: v.mean() * res for k, v in score_rows(trace, gt_mm, srcs, compose, scorer).items()}
        f_clr, f_cr = stored(f"fusion_{run}_{r}_CLR", trace), stored(f"fusion_{run}_{r}_CR", trace)
        orc = np.minimum(f_clr, f_cr).mean() if f_clr is not None else np.nan
        best = min(s["frame"], s["sector"], s["sector_b"]) - s["cr"]
        out.append(f"| {r} | {s['clr']:.3f} | {s['cr']:.3f} | {s['frame']:.3f} | {s['sector']:.3f} | {s['sector_b']:.3f} | {orc:.3f} | {s['cell']:.3f} | {(u_frame < TAU_L).mean():.2f} | {(u_sec < TAU_L).mean():.2f} / {(u_sec_b < TAU_L).mean():.2f} | {best:+.3f} |")
        print(out[-1], flush=True)
    path = DATA / "results/sweep" / f"claim2_audit_{trace.replace('/', '_')}.md"
    path.write_text("\n".join(out) + "\n")
    print("->", path)


def cmd_prior(args, scorer, res) -> None:
    trace = args.trace
    folds = yaml.safe_load(open(REPO / "configs/fusion/folds.yaml"))["locations"]
    loc = next(k for k, v in folds.items() if trace in v)
    train = dev_train_traces(folds, loc)   # protocol v3.1: no final-fold trace
    acc, cnt, cells = np.zeros((1024, 256)), 0, []
    for t in train:
        mm = packed(DATA / "cache/lidar_bev/clean" / t / "occ.npy")
        for i in range(0, mm.shape[0], 8 * BATCH):
            g = unpack(mm, i, min(BATCH, mm.shape[0] - i))[::1]
            g[:, ~MASK] = False
            acc += g.sum(0)
            cnt += len(g)
            cells.append(g.sum((1, 2)))
    mean_map = acc / cnt
    target = float(np.concatenate(cells).mean())
    thr = np.sort(mean_map.ravel())[::-1][int(target) - 1]
    prior = mean_map >= thr
    gt_mm = packed(DATA / "cache/lidar_bev/clean" / trace / "occ.npy")
    n = len(np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy"))
    pr = []
    for i in range(0, n, BATCH):
        b = min(BATCH, n - i)
        pr.append(scorer(np.repeat(prior[None], b, 0), unpack(gt_mm, i, b)))
    prior_m = np.concatenate(pr) * res
    out = [f"# Night camera audit, `{trace}`: how much camera signal remains at night (Chamfer m, mean / median over frames)\n",
           f"Constant prior = mean GT occupancy over the fold's training traces ({', '.join(train)}; every 8th batch of {BATCH} frames, "
           f"{cnt} frames), thresholded to the mean GT cell count ({target:.0f} cells in the FOV). It is what a sensor with no "
           "information about this frame could output at best. Empty map scores on_empty = 64 bins.\n",
           "| map | mean | median | frames better than the prior | frames better than radar |", "|---|---|---|---|---|"]
    radar = stored("R_t_clean_fov56", trace)
    out.append(f"| constant prior | {prior_m.mean():.3f} | {np.median(prior_m):.3f} | — | {(prior_m < radar).mean():.2f} |")
    out.append(f"| radar (clean, t_) | {radar.mean():.3f} | {np.median(radar):.3f} | {(radar < prior_m).mean():.2f} | — |")
    out.append(f"| empty map | {64 * res:.2f} | {64 * res:.2f} | 0.00 | 0.00 |")
    for lvl in ("clean", "night_s1", "night_s2", "night_s3", "night_s4"):
        c = stored(f"C_tc_{lvl}_fov56", trace)
        if c is None:
            continue
        out.append(f"| camera {lvl} | {c.mean():.3f} | {np.median(c):.3f} | {(c < prior_m).mean():.2f} | {(c < radar).mean():.2f} |")
    path = DATA / "results/sweep" / f"night_camera_audit_{trace.replace('/', '_')}.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out)); print("->", path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["oracle", "sector", "prior"])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--run", default="avail_resid_g1")
    p.add_argument("--config", default="configs/fusion/avail_resid_g.yaml")
    p.add_argument("--hahner", default="pp_g1_hahner")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    res = json.load(open(DATA / "iq1m" / args.trace / "radar/radar.json"))["range_resolution"]
    scorer = Scorer(args.device)
    {"oracle": cmd_oracle, "sector": cmd_sector, "prior": cmd_prior}[args.cmd](args, scorer, res)


if __name__ == "__main__":
    main()
