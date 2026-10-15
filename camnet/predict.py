"""Run the trained camera model and write BEV caches in the common layout.

  python camnet/predict.py --run tc_v1 --traces outdoor/fifth --variants clean rain:1 rain:2 ...
Output: <root>/cache/camera_bev/tc_<variant>/<trace>/{occ.npy (packbits [N, 1024, 32]), ts.npy,
        meta.json}; variant names as for the zero-shot model (clean, rain_s2, ...). Degraded
variants degrade the pinhole image exactly like bev/camera_depth.py --degrade. Finished caches
are skipped.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from camnet.data import FOV_COLS, N_AZ, CamBevSet, TraceFrames  # noqa: E402
from camnet.model import CamBEV  # noqa: E402
from iq1m_paths import DATA  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="tc_v1")
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--variants", nargs="+", default=["clean"], help="clean or condition:level")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--frames-from", help="dir of <GT row:06d>.png 640x360 pinhole frames (e.g. Cosmos output, "
                   "augment/cosmos_frames.py); only rows with a file are predicted, the rest stay empty + valid.npy")
    p.add_argument("--name", help="output variant name (default tc_<variant>); required with --frames-from")
    p.add_argument("--out", default=str(DATA / "cache/camera_bev"), help="BEV cache root")
    p.add_argument("--rows-dir", help="only the rows in <rows-dir>/<trace>/cam_<name>.npy (T2 scale-up, 10/15); "
                   "variants without a rows file are skipped; the rest of occ.npy stays empty and valid.npy marks the rows")
    args = p.parse_args()
    if args.frames_from and not args.name:
        p.error("--frames-from needs --name")
    device = torch.device(args.device)
    model = CamBEV(n_az=len(FOV_COLS), pretrained=False).to(device)
    model.load_state_dict(torch.load(DATA / "results/camnet" / args.run / "best.pt", map_location=device))
    model.eval()
    thr = float(json.load(open(DATA / "results/camnet" / args.run / "config.json")).get("threshold", 0.0))
    print(f"logit threshold {thr} (chosen on the validation traces)")
    for t in args.traces:
        tf = TraceFrames(t, need_gt=False)
        for v in args.variants:
            name = args.name or ("tc_clean" if v == "clean" else "tc_" + v.replace(":", "_s"))
            out = Path(args.out) / name / t
            if (out / "ts.npy").exists():
                print(f"{name}/{t}: finished, skipping", flush=True)
                continue
            if args.rows_dir:
                rf = Path(args.rows_dir) / t / f"cam_{name}.npy"
                if not rf.exists():
                    continue
                rows = [int(r) for r in np.load(rf)]
            elif args.frames_from:
                fdir = Path(args.frames_from)
                rows = [i for i in range(len(tf.ts)) if (fdir / f"{i:06d}.png").exists()]
            else:
                rows = list(range(len(tf.ts)))
            out.mkdir(parents=True, exist_ok=True)
            ds = CamBevSet({t: tf}, [(t, i) for i in rows], degrade=None if v == "clean" else v,
                           frames_from=args.frames_from)
            occ = np.lib.format.open_memmap(out / "occ.npy", "w+", np.uint8, (len(tf.ts), N_AZ, 32))
            i = 0
            with torch.no_grad():
                for x, _ in DataLoader(ds, batch_size=args.batch, num_workers=args.workers):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z = model(x.to(device))
                    full = np.zeros((len(x), N_AZ, 256), dtype=bool)
                    full[:, FOV_COLS] = (z.float() > thr).cpu().numpy()
                    full[:, :, 0] = False  # range bin 0 is cleared in the GT
                    occ[rows[i:i + len(x)]] = np.packbits(full, axis=-1)
                    i += len(x)
            occ.flush()
            valid = np.zeros(len(tf.ts), dtype=bool)
            valid[rows] = True
            np.save(out / "valid.npy", valid)
            json.dump({"trace": t, "variant": v, "model": args.run, "frames": len(tf.ts), "threshold": thr,
                       "frames_from": args.frames_from, "valid_frames": len(rows)},
                      open(out / "meta.json", "w"), indent=2)
            np.save(out / "ts.npy", tf.ts)
            print(f"{name}/{t}: {len(rows)} frames", flush=True)


if __name__ == "__main__":
    main()
