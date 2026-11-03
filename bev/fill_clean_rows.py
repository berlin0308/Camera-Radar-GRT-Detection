"""Clean-sensor caches on every assigned row of GRT's 35 training traces (protocol v3 item 11, Po-Lin 10/18: "the most
formal"): the T2 scale-up assigned one scenario per frame and cached only that scenario, so night / mud frames lack the
clean camera (tc_clean) and mud frames the clean radar (GRT tokens + prob). The detection heads read clean maps.

  rows   write cache/t2_scale/rows_fill/<trace>/{cam_tc_clean,clean}.npy: the night + mud rows (camera) and the mud rows
         (radar) that the existing caches do not hold
  (then camnet/predict.py, bev/camera_quality.py [--entropy], bev/grt_tokens_rows.py --variant clean write the missing
   rows under cache/t2_scale/fill/; scripts/run_fill_clean.sh)
  merge  copy those rows into camera_bev/tc_clean/<trace>/{occ,valid,quality,entropy}.npy, append the tokens to
         grt_tokens/occ2d_small/scale/clean/<trace>/{tokens,rows,chamfer0}.npy, and write radar_bev/clean/<trace>/prob.npy
         at the new rows (GRT's frozen unpatch on the tokens, as bev/radar_prob_from_tokens.py). Only rows that were empty
         are written; every array is replaced atomically. Run after RALF's g1r finished (its sector mix reads the caches).

  python bev/fill_clean_rows.py rows
  python bev/fill_clean_rows.py merge
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from iq1m_paths import DATA  # noqa: E402
from scripts.t2_scale_assign import grt_train  # noqa: E402

C = DATA / "cache"
FILL = C / "t2_scale/fill"
ROWS = C / "t2_scale/rows_fill"


def need(t: str):
    a = np.load(C / "t2_scale/assign" / f"{t}.npz")
    scen = a["scen"].astype(str)
    cam = np.sort(a["rows"][scen != "clean"])
    rad = np.sort(a["rows"][np.char.startswith(scen, "mud")])
    valid = np.load(C / "camera_bev/tc_clean" / t / "valid.npy")
    assert not valid[cam].any(), f"{t}: some night / mud rows already have tc_clean"
    return cam, rad


def save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(".fill.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def merge() -> None:
    import torch
    from fusion.token_adapter import load_unpatch
    u = load_unpatch("cuda:0")
    for t in grt_train():
        done = C / "camera_bev/tc_clean" / t / "fill.json"
        if done.exists():
            continue
        cam, rad = need(t)
        d, f = C / "camera_bev/tc_clean" / t, FILL / "camera_bev/tc_clean" / t
        fvalid = np.load(f / "valid.npy")
        assert fvalid[cam].all() and fvalid.sum() == len(cam), t
        occ = np.load(d / "occ.npy", mmap_mode="r+")
        occ[cam] = np.load(f / "occ.npy", mmap_mode="r")[cam]
        occ.flush()
        valid = np.load(d / "valid.npy")
        valid[cam] = True
        save(d / "valid.npy", valid)
        for name in ("quality", "entropy"):
            a, b = np.load(d / f"{name}.npy"), np.load(f / f"{name}.npy")
            assert not a[cam].any() and b[cam].any(), (t, name)
            a[cam] = b[cam]
            save(d / f"{name}.npy", a)
        # radar: append the mud rows' clean tokens; prob at those rows
        td, tf = C / "grt_tokens/occ2d_small/scale/clean" / t, FILL / "grt_tokens/clean" / t
        if len(rad):
            r0, r1 = np.load(td / "rows.npy"), np.load(tf / "rows.npy")
            assert np.array_equal(np.sort(r1), rad) and not np.isin(r1, r0).any(), t
            k0, k1 = np.load(td / "tokens.npy", mmap_mode="r"), np.load(tf / "tokens.npy", mmap_mode="r")
            tok = np.lib.format.open_memmap(td / "tokens.fill.npy", "w+", k0.dtype, (len(r0) + len(r1),) + k0.shape[1:])
            tok[:len(r0)], tok[len(r0):] = k0, k1
            tok.flush()
            del tok
            (td / "tokens.fill.npy").replace(td / "tokens.npy")
            save(td / "rows.npy", np.concatenate([r0, r1]))
            save(td / "chamfer0.npy", np.concatenate([np.load(td / "chamfer0.npy"), np.load(tf / "chamfer0.npy")]))
            rd = C / "radar_bev/clean" / t
            prob = np.load(rd / "prob.npy", mmap_mode="r+")
            rv = np.load(rd / "valid.npy")
            assert not rv[r1].any(), t
            with torch.no_grad():
                for i in range(0, len(r1), 64):
                    q = torch.from_numpy(np.asarray(k1[i:i + 64])).cuda().float()
                    prob[r1[i:i + 64]] = (torch.sigmoid(u(q)[:, 0, 0, :, :, 0]) * 255).to(torch.uint8).cpu().numpy()
            prob.flush()
            rv[r1] = True
            save(rd / "valid.npy", rv)
        json.dump({"camera_rows": int(len(cam)), "radar_rows": int(len(rad)), "source": str(FILL)}, open(done, "w"), indent=1)
        print(f"{t}: camera +{len(cam)}, radar +{len(rad)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["rows", "merge"])
    args = ap.parse_args()
    if args.mode == "merge":
        return merge()
    nc = nr = 0
    for t in grt_train():
        cam, rad = need(t)
        (ROWS / t).mkdir(parents=True, exist_ok=True)
        np.save(ROWS / t / "cam_tc_clean.npy", cam)
        np.save(ROWS / t / "clean.npy", rad)
        nc, nr = nc + len(cam), nr + len(rad)
    print(f"rows to fill: camera {nc}, radar {nr} over {len(grt_train())} traces", flush=True)


if __name__ == "__main__":
    main()
