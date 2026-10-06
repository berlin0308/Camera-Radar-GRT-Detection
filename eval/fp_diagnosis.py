"""Split a BEV prediction's Chamfer into its two directed terms and locate the errors (2026-10-05).

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 python eval/fp_diagnosis.py \
      --pred fusion_bev/avail_gated_v1m/smoke_s4/CLR fusion_bev/avail_gated_v1m/smoke_s4/CR lidar_bev/f_smoke_s4 \
      --lidar lidar_bev/f_smoke_s4 --name smoke_s4

Chamfer (nrdk PolarChamfer2D) = (mean pred->GT distance + mean GT->pred distance) / 2. The first term
grows with *spurious* cells (false positives), the second with *missed* objects. Per prediction this
reports both terms, the share of predicted cells farther than `--far-m` from any GT cell (spurious) and
of GT cells farther than `--far-m` from any predicted cell (missed), each by range band, and which share
of the spurious cells is also occupied in the LiDAR input (`--lidar`: the false returns that reach the
output). Same FOV and units as eval/chamfer_eval.py; frames with an empty map are counted, not scored.
Writes <root>/results/sweep/fp_<name>.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from fusion.dataset import fov_columns  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

BANDS = [(0, 5), (5, 10), (10, 23)]


def load(rel: str, trace: str) -> np.ndarray:
    return np.load(DATA / "cache" / rel / trace / "occ.npy", mmap_mode="r")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pred", nargs="+", required=True, help="cache dirs under <root>/cache (… /<trace>/occ.npy)")
    p.add_argument("--lidar", help="LiDAR input cache of the scenario (to attribute spurious cells)")
    p.add_argument("--gt", default="lidar_bev/clean")
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--every", type=int, default=4, help="score every n-th row")
    p.add_argument("--far-m", type=float, default=1.0)
    p.add_argument("--name", required=True)
    args = p.parse_args()

    fov_cfg = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    fov = fov_columns(fov_cfg["az_min"], fov_cfg["az_max"])
    import json
    res = json.load(open(DATA / "iq1m" / args.trace / "radar/radar.json"))["range_resolution"]
    az = np.linspace(-np.pi / 2, np.pi / 2, 1024)
    gt_all = load(args.gt, args.trace)
    lid_all = load(args.lidar, args.trace) if args.lidar else None
    rows = np.arange(0, gt_all.shape[0], args.every)

    def cells(packed_row: np.ndarray) -> np.ndarray:
        occ = np.unpackbits(packed_row, axis=-1).astype(bool) & fov[:, None]
        return occ

    def xy(occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a, r = np.nonzero(occ)
        rm = r * res
        return np.stack([np.cos(az[a]) * rm, np.sin(az[a]) * rm], 1), rm

    lines = [f"# Error split, `{args.name}` ({args.trace}, every {args.every}th row, FOV, far = {args.far_m} m)\n",
             "| prediction | Chamfer (m) | pred→GT (m) | GT→pred (m) | pred cells / GT cells | spurious share, "
             + " / ".join(f"{a}–{b} m" for a, b in BANDS) + " | missed share, " + " / ".join(f"{a}–{b} m" for a, b in BANDS)
             + " | spurious also in LiDAR input | empty frames |",
             "|---|---|---|---|---|---|---|---|---|"]
    for rel in args.pred:
        pr_all = load(rel, args.trace)
        d_pg, d_gp, n_p, n_g, empty = [], [], 0, 0, 0
        sp = np.zeros(len(BANDS)); sp_n = np.zeros(len(BANDS))
        ms = np.zeros(len(BANDS)); ms_n = np.zeros(len(BANDS))
        sp_lid, sp_tot = 0, 0
        for i in rows:
            pocc, gocc = cells(pr_all[i]), cells(gt_all[i])
            if not pocc.any() or not gocc.any():
                empty += 1
                continue
            pxy, pr = xy(pocc)
            gxy, gr = xy(gocc)
            dp = cKDTree(gxy).query(pxy)[0]  # each predicted cell -> nearest GT cell
            dg = cKDTree(pxy).query(gxy)[0]
            d_pg.append(dp.mean()); d_gp.append(dg.mean())
            n_p += len(dp); n_g += len(dg)
            for k, (a, b) in enumerate(BANDS):
                m = (pr >= a) & (pr < b)
                sp[k] += (dp[m] > args.far_m).sum(); sp_n[k] += m.sum()
                m = (gr >= a) & (gr < b)
                ms[k] += (dg[m] > args.far_m).sum(); ms_n[k] += m.sum()
            if lid_all is not None:
                lid = cells(lid_all[i])
                a_idx, r_idx = np.nonzero(pocc)
                far = dp > args.far_m
                sp_lid += lid[a_idx[far], r_idx[far]].sum(); sp_tot += far.sum()
        d_pg, d_gp = np.array(d_pg), np.array(d_gp)
        sp_share = " / ".join(f"{s / max(n, 1):.2f}" for s, n in zip(sp, sp_n))
        ms_share = " / ".join(f"{s / max(n, 1):.2f}" for s, n in zip(ms, ms_n))
        lid_share = f"{sp_lid / max(sp_tot, 1):.2f}" if lid_all is not None else "—"
        lines.append(f"| `{rel}` | {(d_pg.mean() + d_gp.mean()) / 2:.3f} | {d_pg.mean():.3f} | {d_gp.mean():.3f} | "
                     f"{n_p / max(n_g, 1):.2f} | {sp_share} | {ms_share} | {lid_share} | {empty} / {len(rows)} |")
        print(lines[-1], flush=True)
    lines.append("\nChamfer here averages the two terms over non-empty frames only (eval/chamfer_eval.py scores an empty "
                 "frame as 64 bins), so it is a little below the table value when frames are empty.")
    out = DATA / "results/sweep" / f"fp_{args.name}.md"
    out.write_text("\n".join(lines) + "\n")
    print("->", out)


if __name__ == "__main__":
    main()
