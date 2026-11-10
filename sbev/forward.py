"""Logit shards of a trained v4 column, in the scoreboard's layout and quantiser, under $SCOREBOARD_ROOT = $V4_ROOT (docs/experiments.md "Protocol v4").

Validation: every clean validation frame of the fold (view `clean`, key `clean`), the frames the one `cd_min` threshold is chosen on. Test: every 4th GT row of the fold's
test traces; one shard per distinct input of the 21 rows (clean; night / rain / snow / smoke / mud x S1-S4 on v3.2 radar) plus the two sensor-failure rows (camera
absent, radar absent). `rgrt` has no network: GRT's own probability map as a pseudo-logit, ln(p / (1 - p)) with p = (k + 0.5) / 256 for the stored uint8 level k, so a threshold
on the common grid is a threshold on k. A finished shard is skipped. Model and shards use one GPU.

  SCOREBOARD_PROFILE=v31 SCOREBOARD_ROOT=$V4 python -m sbev.forward --column sbev_cfar --fold fifth --seed 0 --split val --run-root $V4/runs
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from iq1m_paths import DATA
from scoreboard import store
from scoreboard.defs import FOLDS, FOV_COLS, PROFILE, ROOT, quantise
from scoreboard.forward import Out, _levels
from sbev.common import COLUMNS, FAILURE_ROWS, MODE, ROWS21, code_hashes, model_kind, sb_root_v4
from sbev.data import CLEAN, RowSet, items_of, row_spec, shard_key, test_rows
from sbev import model as M


def guard_root() -> None:
    if PROFILE != "v31":
        raise SystemExit("SCOREBOARD_PROFILE=v31 is required")
    if ROOT.resolve() != sb_root_v4().resolve():
        raise SystemExit(f"SCOREBOARD_ROOT={ROOT} is not the v4 store {sb_root_v4()}")
    assert np.array_equal(FOV_COLS, M.FOV_COLS)


def levels(lg: torch.Tensor, fov: torch.Tensor) -> np.ndarray:
    """FOV logits [B, 638, 256] -> the store's uint8 levels, through scoreboard.forward._levels on the full grid."""
    full = lg.new_full((lg.shape[0], M.N_AZ, M.N_RNG), -100.0)
    full[:, fov] = lg
    return _levels(full, fov)


def prob_levels(prob_u8: np.ndarray, fov_cols: np.ndarray) -> np.ndarray:
    """GRT's stored probability levels k [B, 1024, 256] -> pseudo-logit levels [B, 638, 256]."""
    p = (prob_u8[:, fov_cols].astype(np.float64) + 0.5) / 256.0
    return quantise(np.log(p / (1 - p)))


@torch.no_grad()
def run_shard(model, ds, writer, dev, fov) -> None:
    for img, rad, _, kc, kr in DataLoader(ds, batch_size=16, num_workers=10):
        if model is None:                                        # rgrt
            writer.add(prob_levels(rad.numpy(), FOV_COLS))
            continue
        radar = None if model.kind == "none" else (rad.to(dev).float() / 255.0 if model.kind == "grt" else rad.to(dev).float())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(img.to(dev), radar, None, kc.float().to(dev), kr.float().to(dev)).float()
        writer.add(levels(lg, fov))


def test_rows_of(column: str) -> list:
    """[(row name, spec)] a column is scored on: the 21 rows, and the failure rows where a modality can be absent."""
    kind = COLUMNS[column][1]
    names = list(ROWS21) + ([] if kind == "none" else list(FAILURE_ROWS))
    return [(r, row_spec(r)) for r in names]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--column", required=True, choices=sorted(COLUMNS))
    ap.add_argument("--fold", required=True, choices=["fifth", "central", "ptbreeze"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--run-root", help="runs folder (not needed for rgrt)")
    ap.add_argument("--limit", type=int, help="first N frames per shard (smoke)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    guard_root()
    dev, kind = a.device, COLUMNS[a.column][1]
    model, weights = None, {"weights_path": None}
    if a.column != "rgrt":
        run_dir = Path(a.run_root) / f"{a.column}_{a.fold}_s{a.seed}"
        if not (run_dir / "trained.ok").exists():
            raise SystemExit(f"{run_dir} is not trained")
        cfg = json.load(open(run_dir / "run_config.json"))
        if cfg["code"] != code_hashes():
            raise SystemExit("code differs from what trained this run: " + str(sorted(k for k in cfg["code"] if cfg["code"][k] != code_hashes().get(k))))
        model = M.SimpleBEVOcc(model_kind(kind)).to(dev)
        model.load_state_dict(torch.load(run_dir / "final.pt", map_location=dev, weights_only=True))
        model.eval()
        weights = {"weights_path": str(run_dir / "final.pt"), "weights_sha256": store.sha256_file(run_dir / "final.pt"), "gpu": torch.cuda.get_device_name(dev), "nc_derived_weights": True}
    fov = torch.from_numpy(FOV_COLS).to(dev)
    skind = "radar" if a.column == "rgrt" else kind
    cfg_kind = "grt" if a.column == "rgrt" else kind
    t0, n = time.time(), 0
    base = {"method": a.column, "mode": MODE, "seed": a.seed, "fold": a.fold, "protocol": "v4", **weights}

    def dataset(items):
        return RowSet(items, cfg_kind, images=a.column != "rgrt")

    if a.split == "val":
        _, val, _ = items_of(a.fold)
        by = {}
        for t, r, _ in val:
            by.setdefault(t, []).append(r)
        for t, rows in sorted(by.items()):
            rows = np.array(sorted(rows))[:a.limit]
            f = Out(ROOT / "logits", "val_clean", a.fold, []).folder(a.column, MODE, a.seed, "clean", t)
            if store.logit_done(f):
                continue
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
            w = store.LogitWriter(f, rows, ts, {**base, "key": "clean", "trace": t, "split": "val_clean", "scen": ["clean"] * len(rows)})
            try:
                run_shard(model, dataset([(t, int(r), CLEAN) for r in rows]), w, dev, fov)
            except BaseException:
                w.abort()
                raise
            w.close()
            n += len(rows)
            print(f"val {t}: {len(rows)} frames", flush=True)
    else:
        for t in FOLDS[a.fold]:
            rows = test_rows(t)[:a.limit]
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
            seen = set()
            for name, spec in test_rows_of(a.column):
                key = shard_key(spec, skind)
                f = Out(ROOT / "logits", "test", a.fold, []).folder(a.column, MODE, a.seed, key, t)
                if key in seen or store.logit_done(f):
                    continue
                seen.add(key)
                w = store.LogitWriter(f, rows, ts, {**base, "key": key, "trace": t, "split": "test", "row_example": name, "nc_derived": False})
                try:
                    run_shard(model, dataset([(t, int(r), spec) for r in rows]), w, dev, fov)
                except BaseException:
                    w.abort()
                    raise
                w.close()
                n += len(rows)
                print(f"test {t} {key}: {len(rows)} frames ({time.time() - t0:.0f}s)", flush=True)
    print(f"FORWARD {a.column} {a.split} {a.fold} DONE: {n} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
