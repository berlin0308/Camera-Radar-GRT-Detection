"""EXPLORATORY: logit shards of a trained C-lite run in the scoreboard's layout and quantiser (as sbev/forward.py), into the C-lite store, plus the gate's mean weights per frame.

Store (`V4_ROOT` = `SCOREBOARD_ROOT`): <OUT>/clite/v4, with the v4 caches linked (explore.gate.clite_store). Validation: every clean validation frame of the fold (view `clean`); test: every
4th GT row of the fold's test traces, one shard per distinct input of the 21 rows plus camera_absent (camera off) and radar_absent (both radar streams off). Method name `clite`.

  CUDA_VISIBLE_DEVICES=1 python -m explore.gate.clite_forward --split val|test --fold fifth --run-name clite_fifth_s0 --device cuda:0 [--limit N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from explore.gate.clite_data import BothRadarSet  # noqa: E402
from explore.gate.clite_model import CLite  # noqa: E402
from iq1m_paths import DATA  # noqa: E402
from scoreboard import store  # noqa: E402
from scoreboard.defs import FOLDS, FOV_COLS, ROOT  # noqa: E402
from scoreboard.forward import Out  # noqa: E402
from sbev.common import FAILURE_ROWS, ROWS21, sb_root_v4  # noqa: E402
from sbev.data import CLEAN, items_of, row_spec, shard_key, test_rows  # noqa: E402
from sbev.forward import guard_root, levels  # noqa: E402

METHOD, MODE = "clite", "CR"


@torch.no_grad()
def run_shard(model, items, writer, dev, fov, workers: int = 10) -> np.ndarray:
    gates = []
    for img, grt, meta, _, kc, kr in DataLoader(BothRadarSet(items), batch_size=16, num_workers=workers):
        kc, kr = kc.float().to(dev), kr.float().to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(img.to(dev), grt.to(dev).float() / 255.0, meta.to(dev).float(), None, kc, kr, kr).float()
        writer.add(levels(lg, fov))
        gates.append(model.last_gate.float().mean((2, 3)).cpu().numpy())
    return np.concatenate(gates)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--fold", default="fifth")
    ap.add_argument("--run-name", default="clite_fifth_s0")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    guard_root()
    dev = a.device
    run_dir = ROOT / "runs" / a.run_name
    if not (run_dir / "final.pt").exists():
        raise SystemExit(f"{run_dir}: no final.pt")
    cfg = json.load(open(run_dir / "run_config.json"))
    model = CLite().to(dev)
    model.load_state_dict(torch.load(run_dir / "final.pt", map_location=dev, weights_only=True))
    model.eval()
    fov = torch.from_numpy(FOV_COLS).to(dev)
    base = {"method": METHOD, "mode": MODE, "seed": 0, "fold": a.fold, "protocol": "explore-clite", "weights_path": str(run_dir / "final.pt"), "weights_sha256": store.sha256_file(run_dir / "final.pt"),
            "trained_commit": cfg.get("commit"), "gpu": torch.cuda.get_device_name(dev), "nc_derived_weights": True, "exploratory": True}
    gdir = ROOT / "gate" / a.fold
    gdir.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    if a.split == "val":
        _, val, _ = items_of(a.fold)
        by = {}
        for t, r, _ in val:
            by.setdefault(t, []).append(r)
        for t, rows in sorted(by.items()):
            rows = np.array(sorted(rows))[:a.limit]
            f = Out(ROOT / "logits", "val_clean", a.fold, []).folder(METHOD, MODE, 0, "clean", t)
            if store.logit_done(f):
                continue
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
            w = store.LogitWriter(f, rows, ts, {**base, "key": "clean", "trace": t, "split": "val_clean", "scen": ["clean"] * len(rows)})
            try:
                g = run_shard(model, [(t, int(r), CLEAN) for r in rows], w, dev, fov)
            except BaseException:
                w.abort()
                raise
            w.close()
            np.save(gdir / f"val__{t.replace('/', '_')}.npy", g)
            n += len(rows)
            print(f"val {t}: {len(rows)} frames ({time.time() - t0:.0f}s)", flush=True)
    else:
        for t in FOLDS[a.fold]:
            rows = test_rows(t)[:a.limit]
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
            seen = set()
            for name in list(ROWS21) + list(FAILURE_ROWS):
                spec = row_spec(name)
                key = shard_key(spec, "grt")
                f = Out(ROOT / "logits", "test", a.fold, []).folder(METHOD, MODE, 0, key, t)
                if key in seen or store.logit_done(f):
                    continue
                seen.add(key)
                w = store.LogitWriter(f, rows, ts, {**base, "key": key, "trace": t, "split": "test", "row_example": name, "nc_derived": False})
                try:
                    g = run_shard(model, [(t, int(r), spec) for r in rows], w, dev, fov)
                except BaseException:
                    w.abort()
                    raise
                w.close()
                np.save(gdir / f"{key}__{t.replace('/', '_')}.npy", g)
                n += len(rows)
                print(f"test {t} {key}: {len(rows)} frames ({time.time() - t0:.0f}s)", flush=True)
    print(f"C-LITE FORWARD {a.split} {a.fold} DONE: {n} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
