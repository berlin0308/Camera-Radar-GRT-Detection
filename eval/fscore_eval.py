"""Bounded alternatives to Chamfer on the stored predictions (10/16, Po-Lin "快速幫我驗證").

F-score@τ (Tanks and Temples, Knapitsch 2017): precision = share of predicted cells within τ of a GT cell, recall =
share of GT cells within τ of a predicted cell, F = harmonic mean; same per-point minima as nrdk's Chamfer, so the two
are computed together. AP: average precision of a per-cell probability map vs the GT over the FOV (threshold-free),
for the sources that store probabilities (radar `prob.npy`).
Writes results/sweep/fscore_<trace>.md.

  IQ1M_DATA=.../data_s4 python eval/fscore_eval.py --trace outdoor/fifth --every 8 --tau 0.5
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

torch.set_num_threads(4)  # shares the CPU with the training job's loader workers

from eval.polar_chamfer import PolarChamfer2D  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

N_AZ, N_RNG, RES = 1024, 256, 0.0874
FOV = yaml.safe_load(open(REPO / "configs/fov.yaml"))
FOVM = (np.linspace(-90, 90, N_AZ) >= FOV["az_min"]) & (np.linspace(-90, 90, N_AZ) <= FOV["az_max"])
ROWS16 = ["clean"] + [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (1, 2, 3)]
RADAR = lambda r: "clean" if r == "clean" or r.startswith("night") else r  # noqa: E731


class ChamferF(PolarChamfer2D):
    """Chamfer (grid units) plus precision / recall at tau (grid units) from the same per-point minima; the minima come
    from a KD-tree (scipy) instead of nrdk's full distance matrix: same Euclidean distances, ~100x faster on CPU."""

    def __init__(self, tau: float) -> None:
        super().__init__(mode="chamfer")
        self.tau = tau

    def frame(self, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        """bool [az, rng] x 2 -> [chamfer, precision, recall]."""
        px, gx = self.as_points(torch.from_numpy(pred)).numpy(), self.as_points(torch.from_numpy(gt)).numpy()
        if len(px) == 0 or len(gx) == 0:
            return np.array([self.on_empty, 0.0, 0.0])
        d_pred = cKDTree(gx).query(px, k=1)[0]                         # each predicted point -> nearest GT point
        d_gt = cKDTree(px).query(gx, k=1)[0]                           # each GT point -> nearest predicted point
        return np.array([(d_gt.mean() + d_pred.mean()) / 2, (d_pred < self.tau).mean(), (d_gt < self.tau).mean()])


def unpack(packed) -> np.ndarray:
    return np.unpackbits(np.asarray(packed), axis=-1, count=N_RNG).astype(bool) & FOVM[:, None]


def ap_score(p: np.ndarray, g: np.ndarray) -> float:
    o = np.argsort(-p, kind="stable")
    tp = np.cumsum(g[o])
    prec = tp / np.arange(1, len(o) + 1)
    return float((prec * g[o]).sum() / max(g.sum(), 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", default="outdoor/fifth")
    ap.add_argument("--run", default="avail_resid_g1")
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.5)
    args = ap.parse_args()
    c = DATA / "cache"
    gt = np.load(c / "lidar_bev/clean" / args.trace / "occ.npy", mmap_mode="r")
    frames = np.arange(0, len(gt), args.every)
    metric = ChamferF(args.tau / RES)
    srcs = lambda r: {"R": c / "radar_bev" / f"t_{RADAR(r)}" / args.trace, "C": c / "camera_bev" / f"tc_{r}" / args.trace,  # noqa: E731
                      "C+R": c / "fusion_bev" / args.run / r / "CR" / args.trace, "C+L+R": c / "fusion_bev" / args.run / r / "CLR" / args.trace}
    out = [f"# Chamfer vs F-score@{args.tau} m on `{args.trace}` ({len(frames)} frames, every {args.every}th; run `{args.run}`; FOV ±56°)\n",
           "Per row: mean Chamfer (m) / F-score (0–1, precision · recall at τ). Claim 1 under each metric = C+R better than both R and C.\n",
           "| row | R Chamfer | R F | C Chamfer | C F | C+R Chamfer | C+R F | C+L+R Chamfer | C+L+R F | claim 1 by Chamfer | by F |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    win = {"ch": 0, "f": 0}
    rows_done = []
    for r in ROWS16:
        res = {}
        for k, d in srcs(r).items():
            if not (d / "occ.npy").exists():
                continue
            occ = np.load(d / "occ.npy", mmap_mode="r")
            v = np.stack([metric.frame(unpack(occ[i]), unpack(gt[i])) for i in frames])
            ch, p, rc = v[:, 0].mean() * RES, v[:, 1].mean(), v[:, 2].mean()
            res[k] = (ch, 2 * p * rc / max(p + rc, 1e-9), p, rc)
            print(f"  {r} {k}: chamfer {ch:.3f} F {res[k][1]:.3f}", flush=True)
        if not all(k in res for k in ("R", "C", "C+R")):
            continue
        c1 = res["C+R"][0] <= min(res["R"][0], res["C"][0]); f1 = res["C+R"][1] >= max(res["R"][1], res["C"][1])
        win["ch"] += c1; win["f"] += f1
        f = lambda k: f"{res[k][0]:.3f} | {res[k][1]:.3f} ({res[k][2]:.2f}·{res[k][3]:.2f})" if k in res else "— | —"  # noqa: E731
        out.append(f"| {r} | {f('R')} | {f('C')} | {f('C+R')} | {f('C+L+R')} | {'yes' if c1 else 'no'} | {'yes' if f1 else 'no'} |")
        rows_done.append((r, res))
        print(out[-1], flush=True)
    out.append(f"\nClaim 1: by Chamfer **{win['ch']} / {len(rows_done)}**, by F-score **{win['f']} / {len(rows_done)}**.\n")
    # rank agreement of the two metrics across rows, per source
    for k in ("R", "C", "C+R"):
        a = np.array([res[k][0] for _, res in rows_done]); b = np.array([-res[k][1] for _, res in rows_done])
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        out.append(f"- Spearman(Chamfer, −F) over rows, {k}: {np.corrcoef(ra, rb)[0, 1]:.2f}")
    # AP on radar probability maps (threshold-free) vs the thresholded F
    out += ["\n## Threshold-free: AP of the radar probability map vs GT (every %dth frame)\n" % (args.every * 4),
            "| radar variant | AP (prob map) | F at validation threshold | Chamfer at validation threshold |", "|---|---|---|---|"]
    for v in ("clean", "rain_s3", "snow_s3", "smoke_s3", "mud_s3"):
        pf = c / "radar_bev" / v / args.trace / "prob.npy"
        if not pf.exists():
            continue
        prob = np.load(pf, mmap_mode="r")
        aps = []
        for i in frames[::4]:
            g = unpack(gt[i]); p = np.asarray(prob[i])[FOVM].ravel().astype(np.float32); aps.append(ap_score(p, g[FOVM].ravel()))
        rr = dict(rows_done).get(v if v != "clean" else "clean", {}).get("R")
        out.append(f"| {v} | {np.mean(aps):.3f} | {rr[1]:.3f} | {rr[0]:.3f} |" if rr else f"| {v} | {np.mean(aps):.3f} | — | — |")
        print(out[-1], flush=True)
    path = DATA / "results/sweep" / f"fscore_{args.trace.replace('/', '_')}.md"
    path.write_text("\n".join(out) + "\n")
    print("->", path)


if __name__ == "__main__":
    m = ChamferF(2.0)
    a = torch.zeros(1, N_AZ, N_RNG, dtype=torch.bool); b = a.clone(); a[0, 500, 100] = True; b[0, 500, 101] = True
    assert np.allclose(m.frame(a[0].numpy(), b[0].numpy()), [1.0, 1.0, 1.0])  # one bin apart: Chamfer 1 bin, both within tau
    assert abs(m.frame(a[0].numpy(), b[0].numpy())[0] - float(m(a, b)[0])) < 1e-5  # same Chamfer as nrdk  # one bin apart: Chamfer 1 bin, both within tau
    assert abs(ap_score(np.array([.9, .8, .1]), np.array([1, 0, 1])) - (1 + 2 / 3) / 2) < 1e-9
    main()
