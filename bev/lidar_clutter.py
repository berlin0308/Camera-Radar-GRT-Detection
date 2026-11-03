"""LiDAR clutter term (Phase 1b S0.1, 10/09): near-range return density and first-return range per coarse azimuth column.

A medium that scatters the pulse back (fog in the Hahner model, dense smoke) puts returns a few metres in front of the
sensor on every beam; our own simulator removes returns instead. The 17 availability channels see the second
(`obs.npy` traversability) but not the first: dense near-range clutter looks like a healthy, observed LiDAR. This term
reads the finished BEV cache (`occ.npy`, already filtered and height-banded) and writes `clutter.npy` [N, 3, 256] uint8
next to it: [0] occupied cells below NEAR_M per coarse column, x 32 (saturates at 8 cells); [1] first-return range /
R_MAX x 255 (255 = no return); [2] last-return range / R_MAX x 255 (0 = no return). Scattering media put the first
return near AND remove everything far (Hahner S3: 63 of 114k returns beyond 10 m survive), so the frame-level
signature is "no column reaches beyond FAR_M", which a nearby wall never produces on every column. CPU, seconds per
variant.

  python bev/lidar_clutter.py --traces outdoor/fifth ...          # every g_* variant of the traces (skips finished)
  python bev/lidar_clutter.py --check                             # pass bar on fifth: AUROC Hahner S3 vs clean >= 0.9
                                                                  #   for the far-reach score; self-check
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iq1m_paths import DATA  # noqa: E402

N_AZ, N_RNG, CA = 1024, 256, 4
RES_M, NEAR_M, FAR_M, R_MAX = 0.0874, 8.0, 10.0, N_RNG * 0.0874
NEAR = int(NEAR_M / RES_M)
SCALE = 32
FOV = slice(int((90 - 56) / 180 * N_AZ // CA), int((90 + 56) / 180 * N_AZ // CA))  # +-56 deg of the 256 coarse columns


def clutter(occ_packed: np.ndarray) -> np.ndarray:
    """packed occ [n, 1024, 32] -> [n, 3, 256] uint8."""
    occ = np.unpackbits(occ_packed, axis=-1, count=N_RNG).astype(bool)
    n = len(occ)
    near = occ[:, :, :NEAR].sum(-1).reshape(n, N_AZ // CA, CA).sum(-1) / CA          # mean cells < 8 m per column
    hit = occ.any(-1)
    first = np.where(hit, occ.argmax(-1) * RES_M, R_MAX).reshape(n, N_AZ // CA, CA).min(-1)      # m, R_MAX = none
    last = np.where(hit, (N_RNG - 1 - occ[:, :, ::-1].argmax(-1)) * RES_M, 0.0).reshape(n, N_AZ // CA, CA).max(-1)
    return np.stack([np.clip(near * SCALE, 0, 255), np.clip(first / R_MAX * 255, 0, 255),
                     np.clip(last / R_MAX * 255, 0, 255)], 1).astype(np.uint8)


def near_frac(c: np.ndarray) -> np.ndarray:
    """[n, 3, 256] -> [n]: fraction of FOV columns whose first return is below NEAR_M."""
    return (c[:, 1, FOV] / 255 * R_MAX < NEAR_M).mean(-1)


def far_frac(c: np.ndarray) -> np.ndarray:
    """[n, 3, 256] -> [n]: fraction of FOV columns with a return beyond FAR_M (the pass-bar quantity, inverted:
    low = clutter). The mean near density scored 0.68 AUROC on Hahner S3 and near_frac 0.88: nearby buildings vary
    both frame to frame; what no clean frame does is lose every far return at once."""
    return (c[:, 2, FOV] / 255 * R_MAX > FAR_M).mean(-1)


frame_score = far_frac


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run(trace: str, root: Path, prefix: str = "g_") -> None:
    for d in sorted(root.glob(f"{prefix}*/{trace}")):
        if (d / "clutter.npy").exists() or not (d / "meta.json").exists():
            continue
        occ = np.load(d / "occ.npy", mmap_mode="r")
        out = np.concatenate([clutter(np.asarray(occ[i:i + 500])) for i in range(0, len(occ), 500)])
        np.save(d / "clutter.tmp.npy", out)
        (d / "clutter.tmp.npy").replace(d / "clutter.npy")
        print(f"{d.parent.name}/{trace}: near {frame_score(out).mean():.2f} cells/col, "
              f"first return {np.median(out[:, 1, FOV]) / 255 * R_MAX:.1f} m, far-reach frac {far_frac(out).mean():.2f}")


def check(root: Path) -> None:
    occ = np.zeros((1, N_AZ, N_RNG), bool)
    occ[0, :, 20] = True                                       # one return at 1.75 m on every beam
    occ[0, :512, 200] = True                                   # and one at 17.5 m on the left half
    c = clutter(np.packbits(occ, axis=-1))
    assert c.shape == (1, 3, 256) and np.all(c[0, 0] == SCALE) and abs(c[0, 1, 0] / 255 * R_MAX - 1.75) < 0.1
    assert abs(c[0, 2, 0] / 255 * R_MAX - 17.5) < 0.1 and abs(c[0, 2, 255] / 255 * R_MAX - 1.75) < 0.1
    assert np.all(clutter(np.zeros((1, N_AZ, N_RNG // 8), np.uint8))[0] == [[0] * 256, [255] * 256, [0] * 256])
    assert abs(far_frac(c)[0] - 0.5) < 0.01 and near_frac(c)[0] == 1.0   # FOV holds 159 columns
    s = {}
    for v in ("g_clean", "g_hsmoke_s2", "g_hsmoke_s3", "g_hsmoke_s4", "g_smoke_s3", "g_smoke_s4", "g_mud_s3"):
        f = root / v / "outdoor/fifth/clutter.npy"
        if not f.exists():
            run("outdoor/fifth", root)
        s[v] = frame_score(np.load(f))
    print("AUROC (low far-reach = clutter) vs clean:", {v: round(auroc(-s[v], -s["g_clean"]), 3) for v in s if v != "g_clean"})
    print("night = clean LiDAR by construction: AUROC 0.5 (identical caches)")
    ok = auroc(-s["g_hsmoke_s3"], -s["g_clean"]) >= 0.9
    print("PASS" if ok else "FAIL", "Hahner S3 vs clean >= 0.9")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="*", default=[])
    p.add_argument("--root", default=str(DATA / "cache/lidar_bev"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--prefix", default="g_", help="cache variant prefix (u_ = formal benchmark: no filter, 0.6 m cut)")
    a = p.parse_args()
    if a.check:
        check(Path(a.root))
    for t in a.traces:
        run(t, Path(a.root), a.prefix)
