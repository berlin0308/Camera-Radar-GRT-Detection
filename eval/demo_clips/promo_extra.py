# NOT FOR THE OSHKOSH DELIVERABLE: the c_l stage reads the u_clean LiDAR cache made by bev/lidar_observability.py (imports CC BY-NC 4.0 code, third_party/LiDAR_fog_sim)
"""Demo-only extra model outputs for the final promo grid (Po-Lin, 2026-11-17 layout): GRT's 3D front view, the radar-only heads, and C+L.

On the promo data root (promo_prep.PROMO, IQ1M_DATA) and the demo store (v5_demo_det.STORE, V5_ROOT); never a formal result; server5 only.
  grt3d    GRT base (3D occupancy) on every stride-4 row of the clips in promo.yaml (GPU): first-return depth (nrdk.vis.depth_from_polar_occupancy
           of logit > 0, GRT's own depth visualisation) -> <root>/cache/grt3d_depth/<trace>/{depth.npy uint8 [n, el, az], ts.npy}
  heads    the v5 radar-only detection heads R-GRT (r_grt) and R-CFAR (r_cfar_1), fold fifth seed 0 ($IQ1M_DATA formal heads, read only), on the
           promo rows: maps by detect.head_a3.Maps (GRT map / 1-sweep CFAR points, pooled polar 256 x 256), pre-NMS detections by detect.head_a3.predict
           -> <store>/det/<method>/<trace>.npz (v5_demo_det layout, no yaw); NMS and threshold from the head's own selection.json (validation)
  ulidar   the u_clean LiDAR cache of the promo clips (bev/lidar_observability.py --variants clean --no-filter --min-range 0.6 --prefix u_; CPU)
  c_l      C+L (v5 extra 2, fold fifth seed 0, weight-code guard as sbev/forward_v5xl.py) on the promo rows -> <store>/{det,occ}/c_l/<trace>.npz
Every GPU stage appends its seconds to <store>/gpu_log.jsonl.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from iq1m_paths import ROOT, env_python  # noqa: E402
from promo_prep import covered  # noqa: E402

STORE = ROOT / "data_s4/realworld_v4/explore/demo_v5det"
HEADS = ROOT / "data_s4/scoreboard_v5/heads"                  # formal radar-only heads, read only
RUNS_V5X = ROOT / "data_s4/scoreboard_v5/v5x/runs"
HEAD_METHODS = ("r_grt", "r_cfar_1")


def book(what: str, sec: float, frames: int) -> None:
    import torch
    with open(STORE / "gpu_log.jsonl", "a") as f:
        f.write(json.dumps({"column": what, "frames": frames, "seconds": round(sec, 1), "gpu": torch.cuda.get_device_name(0), "host": os.uname().nodename,
                            "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


def promo_traces() -> list:
    import promo_prep as PP
    return sorted({s["trace"] for s in PP.promo_segments()})


def stage_grt3d() -> None:
    import hydra
    import optree
    import torch
    sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))
    from nrdk.framework import Result
    from nrdk.vis.voxels import depth_from_polar_occupancy

    from bev.export_lidar_bev import DATA, build_loader
    r = Result(str(DATA / "iq1m-checkpoints/base/small"))
    cfg = r.config()
    cfg["meta"]["dataset"] = str(DATA / "iq1m")
    cfg["datamodule"]["batch_size"], cfg["datamodule"]["num_workers"] = 4, 4
    transforms = hydra.utils.instantiate(cfg["transforms"])
    model = hydra.utils.instantiate(cfg["lightningmodule"], transforms=transforms)
    model.load_weights(r.best)
    model = model.to("cuda:0").eval()
    t0, n = time.time(), 0
    for t in promo_traces():
        out = DATA / "cache/grt3d_depth" / t
        if (out / "ts.npy").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        deps, ts = [], []
        with torch.no_grad():
            for batch in build_loader(cfg, str(DATA / "iq1m" / t)):
                batch = optree.tree_map(lambda x: x.to("cuda:0"), batch)
                y = model(model.transform(batch))["occ3d"]
                y = y[:, -1] if y.dim() == 5 else y              # [B, el, az, range]
                deps.append(depth_from_polar_occupancy(y > 0).cpu().numpy())
                ts.append(batch["spectrum"].timestamps[:, 0].cpu().numpy())
        np.save(out / "depth.npy", np.concatenate(deps))
        np.save(out / "ts.npy", np.concatenate(ts))
        n += len(np.concatenate(ts))
        print(f"grt3d {t}: {len(np.concatenate(ts))} frames, depth {np.concatenate(deps).shape}", flush=True)
    book("grt3d " + " ".join(promo_traces()), time.time() - t0, n)


def stage_heads() -> None:
    import torch

    from detect.bev_box_head import Head
    from detect.bev_box_head import decode
    from detect.head_a3 import Maps
    from v5_demo_det import demo_rows
    rows = demo_rows()
    t0, n = time.time(), 0
    for m in HEAD_METHODS:
        run = HEADS / f"{m}_fifth_s0"
        if not (run / "trained.ok").exists():
            raise SystemExit(f"{run}: not trained")
        model = Head(Maps.CHANNELS[m]).to("cuda:0")
        model.load_state_dict(torch.load(run / "head.pt", map_location="cuda:0", weights_only=True))
        model.eval()
        mp = Maps(m)
        for t, rr in rows.items():
            if t not in promo_traces() or covered(STORE / "det" / m / f"{t.replace('/', '__')}.npz", rr):
                continue
            from iq1m_paths import DATA
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rr]
            maps = np.stack([mp.get(t, int(r)) for r in rr])
            dets = []
            with torch.no_grad():                              # detect.head_a3.predict, keeping the regressed footprint (it drops it: p[:4])
                for k0 in range(0, len(maps), 16):
                    x = torch.from_numpy(maps[k0:k0 + 16].astype(np.float32)).to("cuda:0")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        hm, reg = model(x)
                    dets += decode(hm.float(), reg.float())
            det = {k: [] for k in ("det_row", "group", "score", "x", "y", "l", "w", "yaw")}
            for j, d in enumerate(dets):
                for g, s, x, y, l, w, yaw in d:                  # the heads regress a footprint (bev_box_head.decode)
                    for k, v in zip(det, (j, 0 if g == "vru" else 1, s, x, y, l, w, yaw)):
                        det[k].append(v)
            p = STORE / "det" / m / f"{t.replace('/', '__')}.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, rows=rr, ts=ts, **{k: np.asarray(v, np.int64 if k in ("det_row", "group") else np.float32) for k, v in det.items()})
            n += len(rr)
            print(f"{m} {t}: {len(rr)} frames, {len(det['score'])} pre-NMS detections", flush=True)
        sel = json.load(open(run / "selection.json"))["selection"]
        ops = json.loads((STORE / "opoints.json").read_text())
        ops["columns"][m] = {"nms_radius_m": {g: sel[g]["nms"] for g in ("vru", "vehicle")}, "score_threshold": {g: sel[g]["thr"] for g in ("vru", "vehicle")},
                             "source": f"{run}/selection.json (fold fifth validation, 0.1 FP/frame)"}
        (STORE / "opoints.json").write_text(json.dumps(ops, indent=1))
    book("heads " + " ".join(HEAD_METHODS), time.time() - t0, n)


def stage_ulidar() -> None:
    py = str(env_python("grt"))
    from iq1m_paths import DATA
    for t in promo_traces():
        if (DATA / "cache/lidar_bev/u_clean" / t / "ts.npy").exists():
            continue
        subprocess.run(["nice", "-n", "19", py, "bev/lidar_observability.py", "--trace", t, "--variants", "clean", "--no-filter", "--min-range", "0.6",
                        "--prefix", "u_", "--jobs", "4"], cwd=REPO, check=True)


def stage_cl() -> None:
    import torch
    from torch.utils.data import DataLoader

    from iq1m_paths import DATA
    from scoreboard.defs import FOV_COLS
    from sbev.data import CLEAN
    from sbev.data_v5xl import RowSetV5xl
    from sbev.det_decode import CELL, XB, ZB, decode_batch
    from sbev.forward import levels
    from sbev.model_v5xl import SimpleBEVDetL
    from sbev.train_v5xl import COLUMNS_V5XL, RADAR_OF_KIND, weight_hashes_v5xl
    from sbev.v5x_equiv import check_weight_code
    from v5_demo_det import demo_rows, vehicle_yaw
    run = RUNS_V5X / "c_l_fifth_s0"
    cfg = json.load(open(run / "run_config.json"))
    if not (run / "trained.ok").exists():
        raise SystemExit(f"{run}: not trained")
    check_weight_code(cfg["code"], weight_hashes_v5xl(), "v5xl")
    kind = COLUMNS_V5XL["c_l"][1]
    torch.cuda.set_per_process_memory_fraction(0.5, torch.device("cuda:0"))
    model = SimpleBEVDetL(RADAR_OF_KIND[kind]).to("cuda:0")
    model.load_state_dict(torch.load(run / "final.pt", map_location="cuda:0", weights_only=True))
    model.eval()
    fov = torch.from_numpy(FOV_COLS).to("cuda:0")
    spec = {**CLEAN, "lidar": "u_clean"}
    t0, n = time.time(), 0
    for t, rr in demo_rows().items():
        if t not in promo_traces() or covered(STORE / "det" / "c_l" / f"{t.replace('/', '__')}.npz", rr):
            continue
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rr]
        lv, det, j = [], {k: [] for k in ("det_row", "group", "score", "x", "y", "yaw")}, 0
        with torch.no_grad():
            for img, rad, _, kc, kr in DataLoader(RowSetV5xl([(t, int(r), spec) for r in rr], kind, targets=False), batch_size=4, num_workers=4):
                radar = None if model.kind == "none" else (rad.to("cuda:0").float() / 255.0 if model.kind == "grt" else rad.to("cuda:0").float())   # sbev.forward_v5.run_pass
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(img.to("cuda:0"), radar, None, kc.float().to("cuda:0"), kr.float().to("cuda:0"))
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
        tag = t.replace("/", "__")
        for sub, arrays in (("occ", {"levels": np.concatenate(lv).astype(np.uint8)}),
                            ("det", {k: np.asarray(v, np.float32 if k in ("score", "x", "y", "yaw") else np.int64) for k, v in det.items()})):
            p = STORE / sub / "c_l" / f"{tag}.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, rows=rr, ts=ts, **arrays)
        n += len(rr)
        print(f"c_l {t}: {len(rr)} frames, {len(det['score'])} pre-NMS detections", flush=True)
    book("c_l", time.time() - t0, n)


def stage_cl_feat() -> None:
    """C+L's BEV feature map: the output of Simple-BEV's bev_compressor (camera features lifted to BEV, fused with the LiDAR input), captured by a forward
    hook in the same forward as stage_cl, on the final cut's clip only. Stored per row as a 3-component PCA (fit on the clip's cells, each component
    clipped to its 1-99 % range) -> uint8 [n, Z, X, 3], and the per-cell L2 norm -> uint8 [n, Z, X]: <store>/feat/c_l/<trace>.npz (Cartesian grid of
    sbev/model.py: rows Z forward 0-22.4 m, columns X right -19.2-19.2 m, 0.1 m)."""
    import torch
    from torch.utils.data import DataLoader

    from iq1m_paths import DATA
    from sbev.data import CLEAN
    from sbev.data_v5xl import RowSetV5xl
    from sbev.model_v5xl import SimpleBEVDetL
    from sbev.train_v5xl import COLUMNS_V5XL, RADAR_OF_KIND, weight_hashes_v5xl
    from sbev.v5x_equiv import check_weight_code
    from v5_demo_det import demo_rows
    import promo_prep as PP
    run = RUNS_V5X / "c_l_fifth_s0"
    cfg = json.load(open(run / "run_config.json"))
    check_weight_code(cfg["code"], weight_hashes_v5xl(), "v5xl")
    kind = COLUMNS_V5XL["c_l"][1]
    torch.cuda.set_per_process_memory_fraction(0.5, torch.device("cuda:0"))
    model = SimpleBEVDetL(RADAR_OF_KIND[kind]).to("cuda:0")
    model.load_state_dict(torch.load(run / "final.pt", map_location="cuda:0", weights_only=True))
    model.eval()
    grab = {}
    model.net.bev_compressor.register_forward_hook(lambda m, i, o: grab.__setitem__("f", o.float()))
    spec = {**CLEAN, "lidar": "u_clean"}
    t0, n = time.time(), 0
    traces = sorted({s["trace"] for s in PP.promo_segments() if s["id"].startswith("F")})
    for t in traces:
        rr = demo_rows()[t]
        if covered(STORE / "feat/c_l" / f"{t.replace('/', '__')}.npz", rr):
            continue
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rr]
        feats = []
        with torch.no_grad():
            for img, rad, _, kc, kr in DataLoader(RowSetV5xl([(t, int(r), spec) for r in rr], kind, targets=False), batch_size=4, num_workers=4):
                radar = None if model.kind == "none" else rad.to("cuda:0").float()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(img.to("cuda:0"), radar, None, kc.float().to("cuda:0"), kr.float().to("cuda:0"))
                feats.append(grab["f"].cpu().numpy().astype(np.float16))       # [B, C, Z, X]
        f = np.concatenate(feats).astype(np.float32)
        N, C, Z, X = f.shape
        cells = f.transpose(0, 2, 3, 1).reshape(-1, C)
        rng = np.random.default_rng(0)
        sample = cells[rng.choice(len(cells), min(200000, len(cells)), replace=False)]
        mu = sample.mean(0)
        _, _, vt = np.linalg.svd(sample - mu, full_matrices=False)
        proj = (cells - mu) @ vt[:3].T
        lo, hi = np.percentile(proj, 1, axis=0), np.percentile(proj, 99, axis=0)
        pca = np.clip((proj - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8).reshape(N, Z, X, 3)
        nrm = np.linalg.norm(cells, axis=1)
        nlo, nhi = np.percentile(nrm, 1), np.percentile(nrm, 99)
        norm = np.clip((nrm - nlo) / (nhi - nlo) * 255, 0, 255).astype(np.uint8).reshape(N, Z, X)
        p = STORE / "feat/c_l" / f"{t.replace('/', '__')}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, rows=rr, ts=ts, pca=pca, norm=norm, channels=C)
        n += N
        print(f"c_l features {t}: {N} frames, [{C}, {Z}, {X}]", flush=True)
    book("c_l_feat", time.time() - t0, n)


def stage_cl_opoint() -> None:
    """C+L's operating point: NMS radius and 0.1 FP/frame threshold on fifth validation, as v5_demo_det.cmd_opoints (IQ1M_DATA = data_s4)."""
    from eval import det_score as S
    from sbev.gate_v5 import choose_nms, column_ap, val_dets, val_truth
    truth, keys, blocks, nb = val_truth("fifth", "det-gt-v1-dev")
    dets = val_dets("c_l", 0, "fifth")
    radius = choose_nms(dets, truth, keys, blocks, nb)
    ser = column_ap(dets, truth, keys, blocks, nb, radius)
    thr = {g: S.threshold_at_fppf(ser[g], 0.1) for g in S.GROUPS}
    ops = json.loads((STORE / "opoints.json").read_text())
    ops["columns"]["c_l"] = {"nms_radius_m": radius, "score_threshold": thr}
    (STORE / "opoints.json").write_text(json.dumps(ops, indent=1))
    print("c_l", ops["columns"]["c_l"], flush=True)


if __name__ == "__main__":
    for st in sys.argv[1:]:
        {"grt3d": stage_grt3d, "heads": stage_heads, "ulidar": stage_ulidar, "c_l": stage_cl, "cl_opoint": stage_cl_opoint,
         "c_l_feat": stage_cl_feat}[st]()
    print("PROMO EXTRA DONE", flush=True)
