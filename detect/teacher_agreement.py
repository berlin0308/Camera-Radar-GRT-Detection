"""Agreement between two pseudo-GT teachers on the same frames (10/16): VoxelNeXt (LiDAR shape prior) vs the lifted
teacher (camera 2D labels on LiDAR points). A box of teacher A is *confirmed* when teacher B has a box of the same
group within the group's match radius (1 m VRU, 2 m vehicle) in the same frame. Both directions, per range band,
inside the ±56° / 22.4 m eval region. Writes results/det3d/teacher_agreement_<trace>.md.

  IQ1M_DATA=.../data_s4 python detect/teacher_agreement.py --trace outdoor/fifth
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from detect.run_lidar_detector import CLASSES  # noqa: E402
from eval.figures import FOV, RMAX  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

RADIUS = {"vru": 1.0, "vehicle": 2.0}
BANDS = [(0, 5), (5, 10), (10, 22.4)]


def load(det: str, cfg: str, trace: str):
    d = np.load(DATA / "cache/det" / det / trace / "det.npz")
    t = yaml.safe_load(open(REPO / cfg))
    th = np.array([t["classes"].get(c, {}).get("thresh", np.inf) for c in CLASSES])
    group = {c: g for g, cs in t["groups"].items() for c in cs}
    cls = np.array(CLASSES)[d["labels"] - 1]
    az = -np.degrees(np.arctan2(d["boxes"][:, 1], d["boxes"][:, 0]))
    r = np.hypot(d["boxes"][:, 0], d["boxes"][:, 1])
    keep = (d["scores"] >= th[d["labels"] - 1]) & (az > FOV[0]) & (az < FOV[1]) & (r < RMAX) & np.isin(cls, list(group))
    g = np.array([group.get(c, "") for c in cls])
    return d["boxes"][keep, :2], g[keep], d["frame"][keep], r[keep], set(d["frames"].tolist())


def confirmed(xa, ga, fa, xb, gb, fb) -> np.ndarray:
    out = np.zeros(len(xa), bool)
    idx_b = {}
    for j, (f, g) in enumerate(zip(fb, gb)):
        idx_b.setdefault((int(f), g), []).append(j)
    for i, (f, g) in enumerate(zip(fa, ga)):
        js = idx_b.get((int(f), g))
        if js:
            out[i] = np.hypot(*(xb[js] - xa[i]).T).min() < RADIUS[g]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--a", default="voxelnext_nusc_full:configs/det_teacher.yaml")
    p.add_argument("--b", default="lifted_seg:configs/det_teacher_lifted.yaml")
    args = p.parse_args()
    (xa, ga, fa, ra, Fa), (xb, gb, fb, rb, Fb) = (load(*s.split(":"), args.trace) for s in (args.a, args.b))
    common = Fa & Fb
    ma, mb = np.isin(fa, list(common)), np.isin(fb, list(common))
    xa, ga, fa, ra = xa[ma], ga[ma], fa[ma], ra[ma]
    xb, gb, fb, rb = xb[mb], gb[mb], fb[mb], rb[mb]
    ca, cb = confirmed(xa, ga, fa, xb, gb, fb), confirmed(xb, gb, fb, xa, ga, fa)
    out = [f"# Teacher agreement on `{args.trace}` ({len(common)} common frames; A = {args.a.split(':')[0]}, B = {args.b.split(':')[0]})\n",
           "| group | range | A boxes | confirmed by B | B boxes | confirmed by A |", "|---|---|---|---|---|---|"]
    for g in ("vru", "vehicle"):
        for lo, hi in [(0, 22.4)] + BANDS:
            sa = (ga == g) & (ra >= lo) & (ra < hi); sb = (gb == g) & (rb >= lo) & (rb < hi)
            out.append(f"| {g} | {lo}–{hi} m | {sa.sum()} | {ca[sa].mean() if sa.any() else float('nan'):.2f} | {sb.sum()} | {cb[sb].mean() if sb.any() else float('nan'):.2f} |")
    path = DATA / "results/det3d" / f"teacher_agreement_{args.trace.replace('/', '_')}.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out)); print("->", path)


if __name__ == "__main__":
    xa = np.array([[0, 0], [5, 5]]); xb = np.array([[0.5, 0], [9, 9]])
    assert confirmed(xa, np.array(["vru", "vru"]), np.array([1, 1]), xb, np.array(["vru", "vru"]), np.array([1, 1])).tolist() == [True, False]
    main()
