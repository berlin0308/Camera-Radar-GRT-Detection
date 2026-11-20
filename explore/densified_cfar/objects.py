"""Object check for the densified-CFAR probe (EXPLORATORY, CPU only; prereg "Secondary"): in-box hits for near pedestrians and vehicles.

det-v1 dev boxes (read only) on fifth test rows, final label pedestrian or vehicle, range <= 10 m. Per box and source: hit = an occupied cell whose centre is
in the footprint grown by 0.25 m (realworld/grt_vru.py Grid.inside, full 1024 x 256 grid); background = share of occupied FOV cells within +-0.5 m of the
box range outside every grown box. Sources: LiDAR GT (ceiling), CFAR (the variant's input), CFAR + densifier, GRT (stored v4 threshold), prior map.

  python -m explore.densified_cfar.objects --variants d1_all d5_all
"""
import argparse
import json

import numpy as np

from explore.densified_cfar.common import OUT, SRC, V4, VARIANTS, Points, occupancy, select, unpack_gt
from realworld.grt_vru import Grid
from scoreboard.defs import FOV_COLS, N_AZ, N_RNG, RES, threshold_level, to_full
from scripts.protocol_v3_report import blocks, boot_means, ci, resample_weights

MARGIN, BG_DR, NEAR = 0.25, 0.5, 10.0
LABELS = SRC / "labels/det_gt/det-gt-v1-dev/boxes.json"


def main() -> None:
    from sbev.forward import prob_levels
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variants", nargs="+", default=["d1_all", "d5_all"])
    a = ap.parse_args()
    P = Points("test_fifth")
    row_pos = {r: i for i, (_, r) in enumerate(P.items)}
    boxes = [b for b in json.load(open(LABELS)) if b["trace"] == "outdoor/fifth" and b["final"] in ("pedestrian", "vehicle")
             and b["row"] in row_pos and np.hypot(b["x"], b["y"]) <= NEAR]
    by_row = {}
    for b in boxes:
        by_row.setdefault(b["row"], []).append(b)
    grid = Grid(N_AZ, N_RNG, RES)
    fovm = np.zeros(N_AZ, bool)
    fovm[FOV_COLS] = True
    prob = np.load(SRC / "cache/radar_bev/clean/outdoor/fifth/prob.npy", mmap_mode="r")
    gtc = np.load(SRC / "cache/lidar_bev/clean/outdoor/fifth/occ.npy", mmap_mode="r")
    ts_all = np.load(SRC / "cache/lidar_bev/clean/outdoor/fifth/ts.npy")
    gthr = json.load(open(V4 / "opoints.json"))["fifth"]["s0"]["rgrt_CR"]["cdmin"]
    pr = json.load(open(OUT / "prior/threshold.json"))["cdmin"]
    pm = np.load(OUT / "prior/mean.npy")
    prior_map = to_full(np.log(np.clip(pm, 1e-6, 1 - 1e-6) / (1 - np.clip(pm, 1e-6, 1 - 1e-6))) > pr)
    dens = {}
    for v in a.variants:
        t = json.load(open(OUT / "runs" / v / "threshold.json"))["cdmin"]
        dens[v] = np.load(OUT / "runs" / v / f"test_fifth.thr{t:+.1f}.npy", mmap_mode="r")
    names = ["gt", "grt", "prior"] + [f"cfar_{v}" for v in a.variants] + [f"dens_{v}" for v in a.variants]
    hit, bg, fill, cls, rng, ts = {n: [] for n in names}, {n: [] for n in names}, {n: [] for n in names}, [], [], []
    for r, bs in sorted(by_row.items()):
        i = row_pos[r]
        g = np.unpackbits(gtc[r], axis=-1, count=N_RNG).astype(bool) & fovm[:, None]
        lv = prob_levels(np.asarray(prob[r:r + 1]), FOV_COLS)[0]
        maps = {"gt": g, "grt": to_full(lv >= threshold_level(gthr)), "prior": prior_map}
        for v in a.variants:
            maps[f"cfar_{v}"] = to_full(occupancy(select(P.get(i), *VARIANTS[v])))
            maps[f"dens_{v}"] = to_full(unpack_gt(dens[v][i]))
        ins = [grid.inside((b["x"], b["y"], b["l"], b["w"], b["yaw"]), MARGIN) for b in bs]
        union = np.zeros((N_AZ, N_RNG), bool)
        for sa, sr, k in ins:
            union[sa, sr] |= k
        for b, (sa, sr, k) in zip(bs, ins):
            R = np.hypot(b["x"], b["y"])
            band = grid.fov & ~union & (np.abs(grid.r[None, :] - R) <= BG_DR) & fovm[:, None]
            for n, m in maps.items():
                hit[n].append(bool(m[sa, sr][k].any()))
                fill[n].append(float(m[sa, sr][k].mean()) if k.any() else np.nan)   # post hoc (not pre-registered): share of the footprint occupied
                bg[n].append(float(m[band].mean()) if band.any() else np.nan)
            cls.append(b["final"])
            rng.append(R)
            ts.append(ts_all[r])
    cls, ts = np.array(cls), np.array(ts)
    summary = {"boxes": {c: int((cls == c).sum()) for c in ("pedestrian", "vehicle")}, "rows": len(by_row), "grt_thr": gthr, "margin_m": MARGIN, "near_m": NEAR}
    for c in ("pedestrian", "vehicle"):
        m = cls == c
        order = np.argsort(ts[m], kind="stable")
        tsm = ts[m][order]
        bid, nb = blocks({"outdoor/fifth": tsm})
        W = resample_weights(nb, 0)
        summary[c] = {"blocks": int(nb)}
        for n in names:
            h = np.array(hit[n], float)[m][order]
            b_ = np.nan_to_num(np.array(bg[n], float)[m][order])
            f_ = np.nan_to_num(np.array(fill[n], float)[m][order])
            B = boot_means(np.stack([h, b_, f_]), bid, W)
            summary[c][n] = {"hit": float(h.mean()), "hit_ci": ci(B[:, 0]), "background": float(b_.mean()), "background_ci": ci(B[:, 1]),
                             "fill_posthoc": float(f_.mean()), "fill_posthoc_ci": ci(B[:, 2])}
    np.savez_compressed(OUT / "objects_boxes.npz", cls=cls, range=np.array(rng), ts=ts, **{f"hit_{n}": np.array(hit[n]) for n in names}, **{f"bg_{n}": np.array(bg[n]) for n in names}, **{f"fill_{n}": np.array(fill[n]) for n in names})
    json.dump(summary, open(OUT / "objects.json", "w"), indent=1, default=float)
    for c in ("pedestrian", "vehicle"):
        print(c, summary["boxes"][c], {n: (round(summary[c][n]["hit"], 3), round(summary[c][n]["fill_posthoc"], 3), round(summary[c][n]["background"], 3)) for n in names})


if __name__ == "__main__":
    main()
