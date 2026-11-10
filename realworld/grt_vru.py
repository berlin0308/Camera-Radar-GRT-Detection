"""Is GRT's probability map already empty at the teacher's VRUs? Per teacher box, what the R heads' input holds (Po-Lin 11/11, via main). CPU, descriptive.

Hypothesis tested (main's, from the det-qual sheets): the R heads miss VRUs at 3-10 m because GRT's clean pre-threshold probability map is already
(near) empty there. Not a score; the boxes are provisional pseudo-labels.

Boxes: VoxelNeXt (nuScenes, OpenPCDet) filtered by configs/det_teacher.yaml (classes, score thresholds, groups vru / vehicle), centre inside the FOV
and <= 22.4 m (eval.figures FOV, RMAX). Real world: the det-qual teacher cache (`voxelnext_rw_detqual`, realworld/det_qual.py) on every test row in
primary windows (5 too-sparse night frames have no boxes). Fifth (I/Q-1M dev fold): fifth's det-v1 VoxelNeXt cache `voxelnext_nusc_full` (every
LiDAR frame, the cache det-v1's provisional labels start from), on every test row (every 4th GT row), filtered by the same rule. A GT row's boxes
are those of the LiDAR frame within 1 ms.

Per box, inside its BEV footprint (centre, length, width, yaw) grown by a margin on every side (0.25 m; 0 m also reported):
  max / mean GRT probability, full grid [1024 az x 256 rng] (cell centres) and the heads' input (max-pooled x4 over azimuth, [256 x 256]);
  CFAR 5-sweep points (sbev.radar_meta.MetaSource, the C+R-CFAR input) whose (x, y) fall inside;
  LiDAR GT-band cells (cache/lidar_bev/clean occ, the occupancy metric's GT) inside;
  background: mean GRT probability (full grid) of the FOV cells at the box's range +-0.5 m that are outside every grown box of the frame.
GRT maps: cache/radar_bev/clean/<trace>/prob.npy (uint8 / 255), the same occ2d checkpoint for both (sha256 840a48ee...).

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 IQ1M_STRIDE=4 python realworld/grt_vru.py measure --set real --segments <labels dir>
  IQ1M_DATA=$CAPSTONE_ROOT/data_s4 IQ1M_STRIDE=4 python realworld/grt_vru.py measure --set fifth
  ... python realworld/grt_vru.py fire           # the legacy head's firing level on fifth (stored head outputs, no model run)
  ... python realworld/grt_vru.py report         # docs/results/v4-realworld-grt-vru.md + figure
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")          # before numpy; spawned workers inherit it (<= 8 threads in all)
import numpy as np  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

MARGINS = (0.0, 0.25)
BG_DR = 0.5
RANGE_BINS = ((0, 2), (2, 5), (5, 10), (10, 22.4))
COND_ORDER = ("day", "dusk", "night", "fifth")
FIFTH = "outdoor/fifth"
FIFTH_TEACHER, REAL_TEACHER = "voxelnext_nusc_full", "voxelnext_rw_detqual"
COLS = ["row", "group", "range_m", "score"] + [f"{k}_m{int(m * 100):02d}" for m in MARGINS for k in
                                                ("max_full", "mean_full", "max_pool", "mean_pool", "cfar", "gt_cells", "bg_mean")]


def out_dir() -> Path:
    from iq1m_paths import SWEEP_DATA
    return SWEEP_DATA / "results/grt_vru"


# ----- geometry (tested in tests/test_realworld_v4.py) -----

class Grid:
    """Cell centres (LiDAR frame, x forward, y left) of a polar BEV grid with n_az columns over -90..+90 deg (BEV azimuth: negative = left)."""

    def __init__(self, n_az: int, n_rng: int, res: float, az_deg: np.ndarray | None = None) -> None:
        from eval.figures import FOV
        self.az = np.linspace(-90, 90, n_az) if az_deg is None else az_deg
        self.r = (np.arange(n_rng) + 0.5) * res
        self.res = res
        a = np.radians(self.az)[:, None]
        self.x, self.y = self.r[None, :] * np.cos(-a), self.r[None, :] * np.sin(-a)
        self.fov = ((self.az > FOV[0]) & (self.az < FOV[1]))[:, None] & (self.r[None, :] <= n_rng * res)

    def window(self, cx: float, cy: float, rho: float) -> tuple:
        """Index slices (az, rng) that hold every cell within rho of (cx, cy)."""
        R = np.hypot(cx, cy)
        r0, r1 = max(0, int((R - rho) / self.res) - 1), min(len(self.r), int((R + rho) / self.res) + 2)
        if R <= rho:
            return slice(0, len(self.az)), slice(r0, r1)
        half = np.degrees(np.arcsin(min(1.0, rho / R))) + 1e-6
        azc = -np.degrees(np.arctan2(cy, cx))
        a0, a1 = np.searchsorted(self.az, azc - half), np.searchsorted(self.az, azc + half, side="right")
        return slice(max(0, a0 - 1), min(len(self.az), a1 + 1)), slice(r0, r1)

    def inside(self, box: tuple, margin: float) -> tuple:
        """(az slice, rng slice, bool mask on that window) of the cells whose centre is in the box footprint grown by `margin`."""
        cx, cy, l, w, yaw = box
        rho = np.hypot(l, w) / 2 + margin
        sa, sr = self.window(cx, cy, rho)
        dx, dy = self.x[sa, sr] - cx, self.y[sa, sr] - cy
        c, s = np.cos(yaw), np.sin(yaw)
        u, v = c * dx + s * dy, -s * dx + c * dy
        return sa, sr, (np.abs(u) <= l / 2 + margin) & (np.abs(v) <= w / 2 + margin)


def in_box_xy(pts: np.ndarray, box: tuple, margin: float) -> int:
    """Number of (x, y) points in the grown footprint."""
    if not len(pts):
        return 0
    cx, cy, l, w, yaw = box
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    c, s = np.cos(yaw), np.sin(yaw)
    return int(((np.abs(c * dx + s * dy) <= l / 2 + margin) & (np.abs(-s * dx + c * dy) <= w / 2 + margin)).sum())


def measure_frame(prob: np.ndarray, gt: np.ndarray, cfar: np.ndarray, boxes: list, full: Grid, pool: Grid) -> list:
    """prob uint8 [1024, 256], gt bool [1024, 256], cfar [n, >= 2] (x, y first), boxes [(group, score, x, y, l, w, yaw)] -> one row per box (COLS[1:])."""
    p = prob.astype(np.float32) / 255
    pp = p.reshape(pool.x.shape[0], -1, p.shape[1]).max(1)
    out = []
    for m in MARGINS:
        union = np.zeros(p.shape, bool)
        masks = []
        for b in boxes:
            sa, sr, k = full.inside(b[2:], m)
            union[sa, sr] |= k
            masks.append((sa, sr, k))
        bg_ok = full.fov & ~union
        cols = []
        for b, (sa, sr, k) in zip(boxes, masks):
            vals = p[sa, sr][k]
            sa2, sr2, k2 = pool.inside(b[2:], m)
            pv = pp[sa2, sr2][k2]
            R = np.hypot(b[2], b[3])
            band = bg_ok & (np.abs(full.r[None, :] - R) <= BG_DR)
            cols.append([vals.max() if len(vals) else np.nan, vals.mean() if len(vals) else np.nan, pv.max() if len(pv) else np.nan,
                         pv.mean() if len(pv) else np.nan, in_box_xy(cfar, b[2:], m), int(gt[sa, sr][k].sum()), p[band].mean() if band.any() else np.nan])
        out.append(cols)
    return [[{"vru": 0, "vehicle": 1}[b[0]], float(np.hypot(b[2], b[3])), b[1]] + [v for mcols in out for v in mcols[i]] for i, b in enumerate(boxes)]


# ----- data -----

def teacher_rows(trace: str, teacher: str, rows: np.ndarray) -> dict:
    """GT row -> [(group, score, x, y, l, w, yaw)] inside the FOV and range, configs/det_teacher.yaml."""
    from iq1m_paths import DATA
    from realworld.det_qual import teacher_boxes
    cfg = yaml.safe_load(open(REPO / "configs/det_teacher.yaml"))
    det = dict(np.load(DATA / "cache/det" / teacher / trace / "det.npz"))
    gt_ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")[rows]
    fts = det["frame_ts"]
    near = np.searchsorted(fts, gt_ts).clip(1, len(fts) - 1)
    near = np.where(np.abs(fts[near] - gt_ts) < np.abs(fts[near - 1] - gt_ts), near, near - 1)
    order = np.argsort(det["frame"], kind="stable")
    fr_sorted = det["frame"][order]
    out = {}
    for r, n, g in zip(rows, near, gt_ts):
        if abs(fts[n] - g) >= 1e-3:
            continue
        lo, hi = np.searchsorted(fr_sorted, det["frames"][n]), np.searchsorted(fr_sorted, det["frames"][n], side="right")
        sub = {k: det[k][order[lo:hi]] for k in ("boxes", "scores", "labels")} | {"frame": np.full(hi - lo, det["frames"][n])}
        out[int(r)] = [(b[0], b[2], b[3], b[4], b[6], b[7], b[9]) for b in teacher_boxes(sub, int(det["frames"][n]), cfg)]
    return out


_W: dict = {}


def _init(trace: str) -> None:
    from eval.figures import N_AZ, N_RNG, RES
    from iq1m_paths import DATA
    from sbev.common import sb_root_v4
    from sbev.radar_meta import MetaSource
    pool_az = np.linspace(-90, 90, N_AZ).reshape(N_AZ // 4, 4).mean(1)
    _W.update(trace=trace, prob=np.load(DATA / "cache/radar_bev/clean" / trace / "prob.npy", mmap_mode="r"),
              occ=np.load(DATA / "cache/lidar_bev/clean" / trace / "occ.npy", mmap_mode="r"),
              meta=MetaSource(sb_root_v4() / "cache/cfar_meta", DATA, sweeps=5), full=Grid(N_AZ, N_RNG, RES), pool=Grid(N_AZ // 4, N_RNG, RES, pool_az))


def _work(item: tuple) -> list:
    r, boxes = item
    from eval.figures import N_RNG
    gt = np.unpackbits(np.asarray(_W["occ"][r]), axis=-1, count=N_RNG).astype(bool)
    cfar = _W["meta"].points("clean", _W["trace"], r)
    return [[r] + row for row in measure_frame(np.asarray(_W["prob"][r]), gt, cfar, boxes, _W["full"], _W["pool"])]


def measure_trace(trace: str, teacher: str, rows: np.ndarray, jobs: int) -> np.ndarray:
    items = [(r, b) for r, b in teacher_rows(trace, teacher, rows).items() if b]
    with mp.get_context("spawn").Pool(jobs, _init, (trace,)) as pool:
        res = pool.map(_work, items, chunksize=16)
    return np.array([x for f in res for x in f], np.float64).reshape(-1, len(COLS))


def cmd_measure(a) -> None:
    from sbev.data import test_rows
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    if a.set == "fifth":
        rows = test_rows(FIFTH)
        np.save(out / "fifth.npy", measure_trace(FIFTH, FIFTH_TEACHER, rows, a.jobs))
        json.dump({"rows": int(len(rows)), "teacher": FIFTH_TEACHER, "cols": COLS}, open(out / "fifth.json", "w"))
        return
    from realworld.det_qual import candidates
    cand = candidates(a.segments)
    meta = {"teacher": REAL_TEACHER, "cols": COLS, "rows": {}}
    for cond, lst in cand.items():
        parts = []
        for t in dict.fromkeys(x[0] for x in lst):
            rows = np.array([r for t2, r, _ in lst if t2 == t])
            parts.append(measure_trace(t, REAL_TEACHER, rows, a.jobs))
        np.save(out / f"real_{cond}.npy", np.concatenate(parts))
        meta["rows"][cond] = len(lst)
    json.dump(meta, open(out / "real.json", "w"))


def cmd_fire(a) -> None:
    """The legacy R head's VRU detections on fifth clean (stored outputs of detect/head_v3.py at its own NMS and score threshold), on the test rows:
    the max of the heads' input (pooled map) within 0.5 m of each detection centre."""
    from detect.head_v3 import nms
    from eval.figures import N_AZ, N_RNG, RES
    from iq1m_paths import DATA, SWEEP_DATA
    from sbev.data import test_rows
    sel = json.load(open(SWEEP_DATA / "results/det3d/head_r_fifth_s0.json"))["selection"]["head"]
    z = np.load(SWEEP_DATA / "results/det3d/head_r_fifth_s0/raw/clean__outdoor_fifth.npz")
    keep = set(test_rows(FIFTH).tolist())
    prob = np.load(DATA / "cache/radar_bev/clean" / FIFTH / "prob.npy", mmap_mode="r")
    pool = Grid(N_AZ // 4, N_RNG, RES, np.linspace(-90, 90, N_AZ).reshape(N_AZ // 4, 4).mean(1))
    teach = teacher_rows(FIFTH, FIFTH_TEACHER, np.array(sorted(keep)))
    hits = {b: [0, 0, 0, 0] for b in RANGE_BINS}       # teacher VRU boxes, with a head VRU box within 1 m; same with GRT max >= 0.5, and hit among those
    h = z["head"]
    starts = np.r_[0, np.flatnonzero(np.diff(h[:, 0])) + 1, len(h)]
    assert np.all(np.diff(h[:, 0]) >= 0), "head outputs are not ordered by frame"
    vals, n_rows = [], 0
    for s0, s1 in zip(starts[:-1], starts[1:]):
        r = int(z["rows"][int(h[s0, 0])])
        if r not in keep:
            continue
        n_rows += 1
        ps = [("vru" if g == 0 else "vehicle", s, x, y, l, w, yaw) for _, g, s, x, y, l, w, yaw in h[s0:s1]]
        dets = [p for p in nms(ps, {g: sel[g]["nms"] for g in sel}) if p[0] == "vru" and p[1] >= sel["vru"]["thr"]]
        pp = (np.asarray(prob[r]).astype(np.float32) / 255).reshape(N_AZ // 4, 4, N_RNG).max(1)
        for tb in teach.get(r, []):
            if tb[0] != "vru":
                continue
            R = np.hypot(tb[2], tb[3])
            b = next((b for b in RANGE_BINS if b[0] <= R < b[1]), None)
            if b is None:
                continue
            hit = any(np.hypot(p[2] - tb[2], p[3] - tb[3]) < 1.0 for p in dets)
            sa, sr, k = pool.inside(tb[2:], 0.25)
            strong = bool(k.any() and pp[sa, sr][k].max() >= 0.5)
            hits[b][0] += 1
            hits[b][1] += hit
            hits[b][2] += strong
            hits[b][3] += hit and strong
        if not dets:
            continue
        for p in dets:
            sa, sr, k = pool.inside((p[2], p[3], 0.0, 0.0, 0.0), 0.5)
            vals.append(float(pp[sa, sr][k].max()) if k.any() else np.nan)
    v = np.array(vals)
    res = {"detections": int(len(v)), "test_rows_with_output": n_rows, "thr": sel["vru"]["thr"], "nms": sel["vru"]["nms"],
           "p10": float(np.nanpercentile(v, 10)), "p25": float(np.nanpercentile(v, 25)), "median": float(np.nanmedian(v)),
           "teacher_vru_hits": {f"{lo}-{hi}": dict(zip(("boxes", "with_head_vru_within_1m", "grt_max_ge_05", "grt_ge_05_and_head"), v_)) for (lo, hi), v_ in hits.items()}}
    json.dump(res, open(out_dir() / "fire.json", "w"), indent=1)
    print(res)


# ----- report -----

def summarise(d: np.ndarray, fire: float, m: str = "m25") -> dict:
    c = {k: i for i, k in enumerate(COLS)}
    mx, bg = d[:, c[f"max_pool_{m}"]], d[:, c[f"bg_mean_{m}"]]
    q = np.nanpercentile(mx, [25, 50, 75]) if len(d) else [np.nan] * 3
    return {"n": int(len(d)), "q25": q[0], "med": q[1], "q75": q[2], "ge05": float(np.mean(mx >= 0.5)) if len(d) else np.nan,
            "ge_fire": float(np.mean(mx >= fire)) if len(d) else np.nan,
            "ratio": float(np.nanmedian(d[:, c[f"mean_full_{m}"]] / np.where(bg > 0, bg, np.nan))) if len(d) and (bg > 0).any() else np.nan,
            "cfar_med": float(np.median(d[:, c[f"cfar_{m}"]])) if len(d) else np.nan,
            "no_gt": float(np.mean(d[:, c[f"gt_cells_{m}"]] == 0)) if len(d) else np.nan,
            "max_full_med": float(np.nanmedian(d[:, c[f"max_full_{m}"]])) if len(d) else np.nan}


def cmd_report(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval.style import apply
    out = out_dir()
    data = {c: np.load(out / f"real_{c}.npy") for c in ("day", "dusk", "night")} | {"fifth": np.load(out / "fifth.npy")}
    fire = json.load(open(out / "fire.json"))
    c = {k: i for i, k in enumerate(COLS)}
    fmt = lambda x, n=2: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"
    L = []
    for m in ("m25", "m00"):
        L += [f"### Margin {0.25 if m == 'm25' else 0.0} m\n",
              "| class | range (m) | condition | boxes | in-box max, pooled: median [IQR] | in-box max, full grid: median | share >= 0.5 | share >= head level | in-box / background | CFAR points (median) | share with no GT cell |",
              "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
        for gname, gi in (("VRU", 0), ("vehicle", 1)):
            for lo, hi in RANGE_BINS:
                for cond in COND_ORDER:
                    d = data[cond]
                    d = d[(d[:, c["group"]] == gi) & (d[:, c["range_m"]] >= lo) & (d[:, c["range_m"]] < hi)]
                    s = summarise(d, fire["p10"], m)
                    L.append(f"| {gname} | {lo}-{hi} | {cond} | {s['n']} | {fmt(s['med'])} [{fmt(s['q25'])}, {fmt(s['q75'])}] | {fmt(s['max_full_med'])} | {fmt(s['ge05'])} | {fmt(s['ge_fire'])} | "
                             f"{fmt(s['ratio'], 1)} | {fmt(s['cfar_med'], 0)} | {fmt(s['no_gt'])} |")
        L.append("")
    L.append("### VRU boxes at 3-10 m (margin 0.25 m)\n")
    L += ["| set | boxes | in-box max, pooled: median [IQR] | in-box max, full grid: median | share >= 0.5 | share >= head level | in-box / background | CFAR points (median) | share with no GT cell |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    real = np.concatenate([data[k] for k in ("day", "dusk", "night")])
    for name, d in (("real, day", data["day"]), ("real, dusk", data["dusk"]), ("real, night", data["night"]), ("real, all", real), ("fifth", data["fifth"])):
        d = d[(d[:, c["group"]] == 0) & (d[:, c["range_m"]] >= 3) & (d[:, c["range_m"]] < 10)]
        s = summarise(d, fire["p10"])
        L.append(f"| {name} | {s['n']} | {fmt(s['med'])} [{fmt(s['q25'])}, {fmt(s['q75'])}] | {fmt(s['max_full_med'])} | {fmt(s['ge05'])} | {fmt(s['ge_fire'])} | {fmt(s['ratio'], 1)} | "
                 f"{fmt(s['cfar_med'], 0)} | {fmt(s['no_gt'])} |")
    L.append("")
    apply("light")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), dpi=120, sharey=True)
    bins = np.linspace(0, 1, 26)
    for k, (lo, hi) in enumerate(((2, 5), (5, 10), (10, 22.4))):
        for cond, col in (("fifth", "#111111"), ("day", "#2F6FB0"), ("dusk", "#8B4DC3"), ("night", "#F0505A")):
            d = data[cond]
            d = d[(d[:, c["group"]] == 0) & (d[:, c["range_m"]] >= lo) & (d[:, c["range_m"]] < hi)]
            if len(d):
                ax[k].hist(d[:, c["max_pool_m25"]], bins, density=True, histtype="step", lw=1.6, color=col, label=f"{'fifth (I/Q-1M)' if cond == 'fifth' else 'real ' + cond} (n={len(d)})")
        ax[k].axvline(fire["p10"], color="#888888", ls="--", lw=1, label=f"head level {fire['p10']:.2f}")
        ax[k].axvline(0.5, color="#BBBBBB", ls=":", lw=1, label="0.5")
        ax[k].set_title(f"VRU boxes, {lo}-{hi} m", fontsize=10)
        ax[k].set_xlabel("in-box max GRT probability (heads' pooled input, footprint + 0.25 m)", fontsize=8)
        ax[k].legend(fontsize=8, frameon=False)
    ax[0].set_ylabel("density")
    fig.tight_layout()
    fp = REPO / "docs/results/v4-realworld-grt-vru.png"
    fig.savefig(fp)
    plt.close(fig)
    (out / "tables.md").write_text("\n".join(L))
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["measure", "fire", "report"])
    ap.add_argument("--set", choices=["real", "fifth"])
    ap.add_argument("--segments", type=Path)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    {"measure": cmd_measure, "fire": cmd_fire, "report": cmd_report}[a.stage](a)


if __name__ == "__main__":
    main()
