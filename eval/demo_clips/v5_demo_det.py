"""Demo-only v5 detections on the batch-A demo segments (eval/demo_clips/segments.yaml, ids 01-05): fold fifth seed 0 checkpoints of C, C+R-GRT, C+R-CFAR.

Not a formal result. Written to the explore store $CAPSTONE_ROOT/data_s4/realworld_v4/explore/demo_v5det (V5_ROOT = SCOREBOARD_ROOT = that store), never to
scoreboard_v4 / scoreboard_v5. No hashed file is edited; the formal v5 runs, validation detections and det-v1 labels are read only.

Stages:
  opoints  (CPU, IQ1M_DATA = data_s4)  per column and class: the NMS radius chosen on fifth validation (sbev.gate_v5.choose_nms, det-gt-v1-dev labels) and the
           score threshold at 0.1 FP per frame on the same validation series (eval.det_score.threshold_at_fppf, det-v1 section 4.3, near bucket)
           -> <store>/opoints.json
  prep     (CPU, IQ1M_DATA = realworld_v4)  every stride-4 GT row (5 Hz) inside the 5 segment windows (+-0.3 s): camera cylinder images
           (sbev.frames_v4.write_group) and 5-sweep CFAR meta (bev/cfar_to_bev.py --meta), as realworld/v4_prepare.py builds them for the scored rows
  forward  (GPU, IQ1M_DATA = realworld_v4)  sbev.model_v5.SimpleBEVDet with the run's final.pt (weight hashes checked as sbev/forward_v5.py does), batch --batch,
           bf16 autocast as in training, a per-process memory fraction; writes per column and trace
             <store>/det/<column>/<trace>.npz   rows, ts, det_row, group (0 VRU, 1 vehicle), score, x, y (pre-NMS, sbev.det_decode), yaw (vehicles: principal
                                                axis of the vehicle-mask blob at the peak; VRU 0)
             <store>/occ/<column>/<trace>.npz   rows, ts, levels uint8 [n, 638, 256] (sbev.forward.levels, the scoreboard quantiser)
           and appends the GPU seconds to <store>/gpu_log.jsonl; stops before a column if the log is over --cap-h (default 0.25 GPU-h).

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4 python eval/demo_clips/v5_demo_det.py opoints
  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 python eval/demo_clips/v5_demo_det.py prep
  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 V5_ROOT=<store> SCOREBOARD_ROOT=<store> SCOREBOARD_PROFILE=v31 python eval/demo_clips/v5_demo_det.py forward
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from iq1m_paths import ROOT, env_python  # noqa: E402
from promo_prep import covered  # noqa: E402

STORE = ROOT / "data_s4/realworld_v4/explore/demo_v5det"
RUNS = ROOT / "data_s4/scoreboard_v5/runs"                     # formal v5 runs, read only
COLUMNS = ("c", "cr_grt", "cr_cfar", "cr_tok", "cr_cfar_1")      # cr_tok: v5 extra 1 (sbev/model_v5x.py), checkpoint under scoreboard_v5/v5x/runs
RUNS_V5X = ROOT / "data_s4/scoreboard_v5/v5x/runs"
FOLD, SEED, LABELS_DEV = "fifth", 0, "det-gt-v1-dev"
FPPF = 0.1                                                     # configs/det_protocol.yaml fp_per_frame (det-v1 section 4.3)
PAD_S = 0.3


def demo_rows() -> dict:
    """{trace: sorted GT rows (stride-4 cache, 5 Hz) inside the batch-A segments' windows}; with DEMO_SET=promo, eval/demo_clips/promo_prep.promo_rows()
    (the same batch-A rows plus the batch-B promo windows)."""
    if os.environ.get("DEMO_SET") == "promo":
        import promo_prep
        return promo_prep.promo_rows()
    import demo_clips as D
    from iq1m_paths import DATA
    out = {}
    for s in D.segments():
        if s["batch"] != "A":
            continue
        ts = np.load(DATA / "cache/lidar_bev/clean" / s["trace"] / "ts.npy")
        r = np.flatnonzero((ts >= s["t0"] - PAD_S) & (ts <= s["t1"] + PAD_S))
        out[s["trace"]] = np.union1d(out.get(s["trace"], np.zeros(0, int)), r).astype(np.int64)
    return out


def cmd_opoints(a) -> None:
    from eval import det_score as S
    from sbev.gate_v5 import choose_nms, column_ap, val_dets, val_truth
    truth, keys, blocks, nb = val_truth(FOLD, LABELS_DEV)
    out = {"fold": FOLD, "seed": SEED, "labels": LABELS_DEV, "fp_per_frame": FPPF, "bucket": "near", "columns": {}}
    old = json.loads((STORE / "opoints.json").read_text())["columns"] if (STORE / "opoints.json").exists() else {}
    for col in COLUMNS:
        if col in old:
            out["columns"][col] = old[col]
            continue
        dets = val_dets(col, SEED, FOLD)
        radius = choose_nms(dets, truth, keys, blocks, nb)
        ser = column_ap(dets, truth, keys, blocks, nb, radius)
        thr = {g: S.threshold_at_fppf(ser[g], FPPF) for g in S.GROUPS}
        out["columns"][col] = {"nms_radius_m": radius, "score_threshold": thr,
                               "val_recall_at_threshold": {g: (ser[g].recall_at(thr[g]) if thr[g] is not None else None) for g in S.GROUPS}}
        print(col, out["columns"][col], flush=True)
    STORE.mkdir(parents=True, exist_ok=True)
    (STORE / "opoints.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {STORE / 'opoints.json'}")


def cmd_prep(a) -> None:
    rows = demo_rows()
    (STORE / "rows").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, IQ1M_STRIDE="4", JAXTYPING_DISABLE="1", OMP_NUM_THREADS="4", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
    py, cfar = str(env_python("grt")), str(env_python("cfar"))
    for t, r in rows.items():
        f = STORE / "rows" / f"{t.replace('/', '__')}.npy"
        np.save(f, r)
        print(f"{t}: {len(r)} rows", flush=True)
        if not covered(STORE / "cache/frames/clean" / t / "rows.npy", r):
            subprocess.run(["nice", "-n", "19", py, "-c", "import sys, numpy as np; from sbev.frames_v4 import write_group; "
                            f"print(write_group(('clean', '{t}', np.load(sys.argv[1]), '{STORE}')))", str(f)], cwd=REPO, env=env, check=True)
        if not covered(STORE / "cache/cfar_meta/clean" / t / "rows.npy", r):
            subprocess.run(["nice", "-n", "19", cfar, "bev/cfar_to_bev.py", "--meta", "--rows", str(f), "--sweeps", "5", "--az-sign", "-1", "--batch", "4",
                            "--jobs", "4", "--degrade", "clean", "--out", str(STORE / "cache/cfar_meta/clean"), "--traces", t], cwd=REPO, env=env, check=True)
    print("PREP DONE", flush=True)


def vehicle_yaw(mask: np.ndarray, iz: int, ix: int) -> float:
    """Principal axis of the vehicle-mask blob (prob > 0.5) holding the peak cell, as a LiDAR-frame yaw (x forward = Z, y left = -X); 0 if no blob."""
    from scipy import ndimage
    lab, _ = ndimage.label(mask > 0.5)
    k = lab[iz, ix]
    if k == 0:
        return 0.0
    zz, xx = np.nonzero(lab == k)
    if len(zz) < 5:
        return 0.0
    pts = np.stack([zz.astype(float), -xx.astype(float)], 1)          # (x forward, y left) in cells
    pts -= pts.mean(0)
    w, v = np.linalg.eigh(pts.T @ pts)
    d = v[:, -1]
    return float(np.arctan2(d[1], d[0]))


def cmd_forward(a) -> None:
    import torch
    from torch.utils.data import DataLoader

    from iq1m_paths import DATA
    from scoreboard.defs import FOV_COLS
    from sbev.common_v5 import COLUMNS_V5, sb_root_v5, weight_hashes_v5
    from sbev.data import CLEAN
    from sbev.data_v5 import RowSetV5, model_kind_v5
    from sbev.det_decode import CELL, XB, ZB, decode_batch
    from sbev.forward import levels
    from sbev.model_v5 import SimpleBEVDet
    if sb_root_v5().resolve() != STORE.resolve():
        raise SystemExit(f"V5_ROOT must be the demo store {STORE}")
    if os.environ.get("SCOREBOARD_PROFILE") != "v31":
        raise SystemExit("SCOREBOARD_PROFILE=v31 is required")
    log = STORE / "gpu_log.jsonl"
    used = sum(json.loads(x)["seconds"] for x in log.read_text().splitlines()) / 3600 if log.exists() else 0.0
    dev = a.device
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction, torch.device(dev))
    rows = {t: np.load(STORE / "rows" / f"{t.replace('/', '__')}.npy") for t in demo_rows()}
    now = weight_hashes_v5()
    for col in a.columns:
        if all(covered(STORE / "det" / col / f"{t.replace('/', '__')}.npz", rows[t]) for t in rows):
            print(f"{col}: done, skipping", flush=True)
            continue
        if used >= a.cap_h:
            raise SystemExit(f"GPU cap reached: {used:.3f} GPU-h logged >= {a.cap_h}")
        tok = col == "cr_tok"
        run = (RUNS_V5X if tok else RUNS) / f"{col}_{FOLD}_s{SEED}"
        cfg = json.load(open(run / "run_config.json"))
        if not (run / "trained.ok").exists() or cfg.get("smoke"):
            raise SystemExit(f"{run}: not a finished run")
        if tok:
            from sbev.data_v5x import RowSetV5x
            from sbev.model_v5x import SimpleBEVDetTok
            from sbev.train_v5x import COLUMNS_V5X, weight_hashes_v5x
            from sbev.v5x_equiv import check_weight_code
            check_weight_code(cfg["code"], weight_hashes_v5x(), "v5x")
            kind = COLUMNS_V5X[col][1]
        elif cfg["code"] != now:
            raise SystemExit(f"{run}: weight code differs from this checkout")
        else:
            kind = COLUMNS_V5[col][1]
        t0 = time.time()
        model = (SimpleBEVDetTok() if tok else SimpleBEVDet(model_kind_v5(kind))).to(dev)
        model.load_state_dict(torch.load(run / "final.pt", map_location=dev, weights_only=True))
        model.eval()
        fov = torch.from_numpy(FOV_COLS).to(dev)
        n = 0
        for t, rr in rows.items():
            if covered(STORE / "det" / col / f"{t.replace('/', '__')}.npz", rr) and a.limit is None:
                continue                                         # this (column, trace) is done
            rr = rr[:a.limit]
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rr]
            ds = (RowSetV5x if tok else RowSetV5)([(t, int(r), CLEAN) for r in rr], kind, targets=False)
            lv, det = [], {k: [] for k in ("det_row", "group", "score", "x", "y", "yaw")}
            j = 0
            with torch.no_grad():
                for img, rad, _, kc, kr in DataLoader(ds, batch_size=a.batch, num_workers=4):
                    radar = None if model.kind == "none" else (rad.to(dev).float() / 255.0 if model.kind == "grt" else rad.to(dev).float())
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(img.to(dev), radar, None, kc.float().to(dev), kr.float().to(dev))
                    lv.append(np.asarray(levels(out["occ"].float(), fov)))
                    centre = out["centre"].float()[:, 0].cpu().numpy()
                    masks = torch.sigmoid(out["seg"].float()[:, 1:3]).cpu().numpy()
                    for b, dd in enumerate(decode_batch(centre, masks)):
                        for g, s, x, y in dd:
                            gi = 0 if g == "vru" else 1
                            iz = int(np.clip((x - ZB[0]) / CELL, 0, centre.shape[1] - 1))
                            ix = int(np.clip((-y - XB[0]) / CELL, 0, centre.shape[2] - 1))
                            for k, v in zip(det, (j + b, gi, s, x, y, vehicle_yaw(masks[b, 1], iz, ix) if gi == 1 else 0.0)):
                                det[k].append(v)
                    j += len(centre)
            n += len(rr)
            tag = t.replace("/", "__")
            for sub, arrays in (("occ", {"levels": np.concatenate(lv).astype(np.uint8)}),
                                ("det", {k: np.asarray(v, np.float32 if k in ("score", "x", "y", "yaw") else np.int64) for k, v in det.items()})):
                p = STORE / sub / col / f"{tag}.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_name(p.stem + ".tmp.npz")
                np.savez_compressed(tmp, rows=rr, ts=ts, **arrays)
                os.replace(tmp, p)
            print(f"{col} {t}: {len(rr)} frames, {len(det['score'])} pre-NMS detections", flush=True)
        sec = time.time() - t0
        used += sec / 3600
        with open(log, "a") as f:
            f.write(json.dumps({"column": col, "frames": n, "seconds": round(sec, 1), "gpu": torch.cuda.get_device_name(dev), "batch": a.batch,
                                "host": os.uname().nodename, "limit": a.limit, "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        print(f"{col}: {n} frames in {sec:.0f}s on {torch.cuda.get_device_name(dev)}; logged total {used:.4f} GPU-h", flush=True)
        del model
        torch.cuda.empty_cache()
    print(f"FORWARD DONE: {used:.4f} GPU-h logged", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("opoints")
    sub.add_parser("prep")
    f = sub.add_parser("forward")
    f.add_argument("--columns", nargs="*", default=list(COLUMNS))
    f.add_argument("--batch", type=int, default=4)
    f.add_argument("--mem-fraction", type=float, default=0.5)
    f.add_argument("--cap-h", type=float, default=0.25)
    f.add_argument("--limit", type=int)
    f.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    {"opoints": cmd_opoints, "prep": cmd_prep, "forward": cmd_forward}[a.cmd](a)


if __name__ == "__main__":
    main()
