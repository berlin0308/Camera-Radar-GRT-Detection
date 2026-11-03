"""Per-azimuth image quality of the frames the trained camera model sees (availability input).

For every GT row and camera variant, from the same (degraded) cylindrical image camnet/predict.py feeds
the model (camnet/data.py::CamBevSet: pinhole frame -> augment/camera_physics.py -> cylinder):
  quality.npy  uint8 [N, 3, 256]   per coarse azimuth cell (4 BEV columns; 0 outside the camera FOV):
     [0] brightness        mean grey level
     [1] contrast, near    mean |gradient| in the lower image (elevation < -3 deg: the ground nearby)
     [2] contrast, far     mean |gradient| in the horizon band (-3 .. +6 deg: what is far away)
written next to the camera BEV cache, <root>/cache/camera_bev/tc_<variant>/<trace>/. Nothing is learned:
a dark frame has low brightness and contrast everywhere, smoke or rain flatten the horizon band first.

  python bev/camera_quality.py --traces outdoor/fifth --variants clean night:4 smoke:3 --workers 8
`--entropy` (10/08, B1 baseline) writes `entropy.npy` uint8 [N, 256] instead: the local Shannon entropy of the same
grey image (bev/entropy.py, 16 x 16 blocks, bits x 32) per coarse azimuth cell, 0 outside the camera FOV.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from bev.entropy import SCALE, column_entropy  # noqa: E402
from camnet.data import CYL, EL, FOV, CamBevSet, TraceFrames  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

N_COARSE = 256
FAR_EL = (-3.0, 6.0)
GAIN = 8.0  # mean |gradient| (grey levels) -> uint8


def variant_name(v: str) -> str:
    return "tc_clean" if v == "clean" else "tc_" + v.replace(":", "_s")


def quality(x: torch.Tensor) -> np.ndarray:
    """uint8 images [B, 3, H, W] (cylindrical, columns uniform in azimuth over the FOV) -> [B, 3, 256]."""
    g = x.float().mean(1)                                    # [B, H, W]
    grad = torch.zeros_like(g)
    grad[:, :, 1:] += (g[:, :, 1:] - g[:, :, :-1]).abs()
    grad[:, 1:] += (g[:, 1:] - g[:, :-1]).abs()
    h, w = g.shape[1:]
    row = lambda el: int(round((EL[1] - el) / (EL[1] - EL[0]) * h))  # noqa: E731  (top row = EL[1])
    far, near = slice(row(FAR_EL[1]), row(FAR_EL[0])), slice(row(FAR_EL[0]), h)
    per_col = torch.stack([g.mean(1), grad[:, near].mean(1) * GAIN, grad[:, far].mean(1) * GAIN], 1)  # [B, 3, W]
    return np.clip(np.rint(to_cells(per_col.numpy())), 0, 255).astype(np.uint8)


def to_cells(pc: np.ndarray) -> np.ndarray:
    """Per-column values [B, C, W] (columns uniform in azimuth over the FOV) -> mean per coarse cell [B, C, 256]."""
    w = pc.shape[-1]
    az = np.linspace(FOV[0], FOV[1], w)
    cell = np.clip(((az + 90.0) / 180.0 * N_COARSE).astype(int), 0, N_COARSE - 1)
    out = np.zeros(pc.shape[:2] + (N_COARSE,), dtype=np.float32)
    cnt = np.bincount(cell, minlength=N_COARSE).astype(np.float32)
    for c in range(pc.shape[1]):
        for b in range(len(pc)):
            out[b, c] = np.bincount(cell, weights=pc[b, c], minlength=N_COARSE)
    out /= np.maximum(cnt, 1.0)
    return out


def entropy(x: torch.Tensor) -> np.ndarray:
    """uint8 images [B, 3, H, W] -> uint8 [B, 256]: local entropy of the grey image per coarse azimuth cell."""
    g = x.float().mean(1).round().clamp(0, 255).to(torch.uint8).numpy()
    return np.clip(np.rint(to_cells(column_entropy(g)[:, None])[:, 0] * SCALE), 0, 255).astype(np.uint8)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--variants", nargs="+", default=["clean"], help="clean or condition:level")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, help="only the first N rows (tests; nothing is written)")
    p.add_argument("--entropy", action="store_true", help="write entropy.npy (B1 baseline) instead of quality.npy")
    p.add_argument("--out", default=None, help="camera BEV cache root (default DATA/cache/camera_bev)")
    p.add_argument("--rows-dir", help="only the rows in <rows-dir>/<trace>/cam_<variant name>.npy (T2 scale-up, 10/15); "
                   "variants without a rows file are skipped, other rows stay 0")
    args = p.parse_args()
    name, fn, shape = ("entropy", entropy, (N_COARSE,)) if args.entropy else ("quality", quality, (3, N_COARSE))
    assert CYL[0] > 0
    for t in args.traces:
        tf = TraceFrames(t, need_gt=False)
        n = len(tf.ts)
        for v in args.variants:
            out = Path(args.out or DATA / "cache/camera_bev") / variant_name(v) / t / f"{name}.npy"
            if out.exists() and not args.limit:
                print(f"{out}: finished, skipping", flush=True)
                continue
            if args.rows_dir:
                rf = Path(args.rows_dir) / t / f"cam_{variant_name(v)}.npy"
                if not rf.exists():
                    continue
                rows = [int(r) for r in np.load(rf)]
                q = np.zeros((n,) + shape, dtype=np.uint8)
            else:
                rows = list(range(n if not args.limit else min(n, args.limit)))
                q = np.zeros((len(rows),) + shape, dtype=np.uint8)
            ds = CamBevSet({t: tf}, [(t, i) for i in rows], degrade=None if v == "clean" else v)
            i = 0
            for x, _ in DataLoader(ds, batch_size=args.batch, num_workers=args.workers):
                idx = rows[i:i + len(x)] if args.rows_dir else slice(i, i + len(x))
                q[idx] = fn(x)
                i += len(x)
            if args.entropy:
                print(f"{variant_name(v)}/{t}: {len(rows)} rows, mean entropy in the FOV {q[rows][:, q[rows[0]] > 0].mean() / SCALE:.2f} bits", flush=True)
            else:
                qr = q[rows]
                m = qr[:, :, qr[0, 0] > 0].mean((0, 2)) if (qr[0, 0] > 0).any() else np.zeros(3)
                print(f"{variant_name(v)}/{t}: {len(rows)} rows, mean brightness {m[0]:.0f}, contrast near {m[1]:.0f}, far {m[2]:.0f}", flush=True)
            if not args.limit:
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".tmp.npy")
                np.save(tmp, q)
                tmp.replace(out)


if __name__ == "__main__":
    main()
