"""GPU stage (explore/standing-vru): intermediate maps of the v5 C and C+R-GRT networks (fifth, seed 0) on a handful of dev frames.

Loads the trained `runs/<column>_fifth_s0/final.pt` into sbev.model_v5.SimpleBEVDet exactly as sbev/forward_v5.py does (nothing in sbev/ is edited) and
registers forward hooks on Segnet's `bev_compressor`:
  cam_energy   L2 norm over the lifted camera features (128 channels x 8 height bins = 1024, the part of the compressor's input that comes from the image)
  grt_in       the radar channel of the compressor's input (GRT probability map resampled to the BEV grid; C+R-GRT only)
  fused_energy L2 norm over the compressor's 128-channel output (the BEV the decoder reads; for C it is the camera BEV)
  fused_pca    the first three principal components of that output over the frame's cells, scaled to 0-1 (per-frame colours)
  occ, vru, veh  sigmoid of segmentation channels 0 / 1 / 2; centre = the centre head (sigmoid inside the head)
  score        centre x VRU mask: the quantity sbev.det_decode ranks VRU detections by
Variants (sbev.data.row_spec): clean, camera_absent (camera features zeroed), radar_absent (radar map zeroed), or any weather row name.
Check: det_decode on the same outputs is compared with the stored det.npz of the clean row (bf16 autocast, as forward_v5), and the maximum score difference is printed.
Dev fold fifth only (fusion.dev_split.refuse_final). GPU 0 or 1 only (CUDA_VISIBLE_DEVICES must be pinned by the caller).

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python analysis/standing_vru/feature_maps.py --rows 5820 10368 --models c cr_grt --variants clean camera_absent radar_absent --out <npz>
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

TRACE = "outdoor/fifth"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", nargs="+", type=int, required=True)
    ap.add_argument("--models", nargs="+", default=["c", "cr_grt"])
    ap.add_argument("--variants", nargs="+", default=["clean"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--fused-rows", nargs="*", type=int, default=None, help="rows whose 128-channel fused PCA is saved (default: all)")
    a = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1"), "pin CUDA_VISIBLE_DEVICES=0 or 1 (GPUs 2 and 3 belong to the v5 training)"
    from fusion.dev_split import refuse_final
    refuse_final([TRACE])
    from sbev.common_v5 import COLUMNS_V5, sb_root_v5
    from sbev.data import CLEAN
    from sbev.data_v5 import RowSetV5, model_kind_v5, row_spec_v5
    from sbev.det_decode import decode_batch, load_det
    from sbev.forward_v5 import det_path
    from sbev.model_v5 import SimpleBEVDet
    dev = "cuda:0"
    torch.backends.cudnn.benchmark = False
    out, t_all = {}, time.time()
    for col in a.models:
        kind = COLUMNS_V5[col][1]
        run = sb_root_v5() / "runs" / f"{col}_fifth_s0"
        assert (run / "trained.ok").exists()
        model = SimpleBEVDet(model_kind_v5(kind)).to(dev)
        model.load_state_dict(torch.load(run / "final.pt", map_location=dev, weights_only=True))
        model.eval()
        cap = {}
        h1 = model.net.bev_compressor.register_forward_pre_hook(lambda m, i: cap.__setitem__("in", i[0]))
        h2 = model.net.bev_compressor.register_forward_hook(lambda m, i, o: cap.__setitem__("out", o))
        stored = load_det(det_path(col, 0, "clean", TRACE))
        for var in a.variants:
            if var in ("camera_absent", "radar_absent") and kind == "none":
                continue
            spec = CLEAN if var == "clean" else row_spec_v5(var)
            ds = RowSetV5([(TRACE, r, spec) for r in a.rows], kind, targets=False)
            res = {}
            with torch.no_grad():
                for j, (img, rad, _, kc, kr) in enumerate(DataLoader(ds, batch_size=len(a.rows), num_workers=0)):
                    radar = None if model.kind == "none" else (rad.to(dev).float() / 255.0 if model.kind == "grt" else rad.to(dev).float())
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o = model(img.to(dev), radar, None, kc.float().to(dev), kr.float().to(dev))
                    seg, centre = o["seg"].float(), o["centre"].float()[:, 0]
                    ci, co = cap["in"].float(), cap["out"].float()
                    n_cam = 128 * 8
                    res["cam_energy"] = ci[:, :n_cam].norm(dim=1).cpu().numpy()
                    res["grt_in"] = ci[:, n_cam].cpu().numpy() if ci.shape[1] > n_cam else np.zeros_like(res["cam_energy"])
                    res["fused_energy"] = co.norm(dim=1).cpu().numpy()
                    pcs = []
                    for b in range(co.shape[0]):
                        v = co[b].reshape(co.shape[1], -1).T
                        v = v - v.mean(0)
                        q = torch.linalg.svd(v[::7], full_matrices=False)[2][:3]
                        p = (v @ q.T).T.reshape(3, *co.shape[2:])
                        lo, hi = p.flatten(1).quantile(0.01, dim=1)[:, None, None], p.flatten(1).quantile(0.99, dim=1)[:, None, None]
                        pcs.append(((p - lo) / (hi - lo + 1e-6)).clamp(0, 1).cpu().numpy())
                    res["fused_pca"] = np.stack(pcs).astype(np.float16)
                    pr = torch.sigmoid(seg)
                    res["occ"], res["vru"], res["veh"] = (pr[:, k].cpu().numpy() for k in range(3))
                    res["centre"] = centre.cpu().numpy()
                    res["score"] = (centre * pr[:, 1]).cpu().numpy()
                    dets = decode_batch(centre.cpu().numpy(), pr[:, 1:3].cpu().numpy())
            if var == "clean":                              # fidelity check against the stored forward of the same network and rows
                worst = 0.0
                for r, d in zip(a.rows, dets):
                    ref = sorted(s for g, s, x, y in stored[r])[::-1]
                    mine = sorted(s for g, s, x, y in d)[::-1]
                    k = min(len(ref), len(mine), 10)
                    worst = max(worst, float(np.abs(np.array(ref[:k]) - np.array(mine[:k])).max()) if k else 0.0)
                print(f"{col} clean: top-10 detection scores vs stored det.npz, max |diff| = {worst:.4f} (n det {[len(d) for d in dets]} vs stored {[len(stored[r]) for r in a.rows]})", flush=True)
            for k, v in res.items():
                for i, r in enumerate(a.rows):
                    if k == "fused_pca" and a.fused_rows is not None and r not in a.fused_rows:
                        continue
                    out[f"{col}|{var}|{r}|{k}"] = v[i].astype(np.float16) if k != "fused_pca" else v[i]
            out[f"{col}|{var}|dets"] = json.dumps({str(r): d for r, d in zip(a.rows, dets)})
            print(f"{col} {var}: {len(a.rows)} frames ({time.time() - t_all:.0f} s)", flush=True)
        h1.remove(), h2.remove()
        del model
        torch.cuda.empty_cache()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print("wrote", a.out, "total", f"{time.time() - t_all:.0f} s, peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
