"""Assign one degradation scenario to every T2 scale-up frame (10/15) and write the row lists the exporters read.

Pool: GRT's 35 training traces (outdoor + bike `train` lists) at every 8th GT row of the data root, and the 7 held-out
traces' fold train / val rows (fusion.dataset.split_train_val, configs/fusion/folds.yaml). A frame gets one scenario,
drawn reproducibly from (trace, row):
  GRT-train traces: clean 0.4, night_s2 / night_s3 / mud_s2 / mud_s3 0.15 each. Their camera has no depth cache, and
                    rain / snow / smoke need depth (augment/camera_physics.py); night and mud do not.
  held-out traces : clean 0.2, night / rain / snow / smoke / mud at S2 and S3 0.08 each (all camera caches exist).
Writes DATA/cache/t2_scale/assign/<trace>.npz (rows, scen, split) and DATA/cache/t2_scale/rows/<trace>/<name>.npy:
  <radar variant>.npy  rows whose radar is that variant (clean for clean and night), for bev/grt_tokens_rows.py
  cam_<camera variant>.npy  rows of the GRT-train traces needing that camera variant, for camnet / camera_quality.

  python scripts/t2_scale_assign.py
"""
import sys
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from fusion.dataset import TraceCache, split_train_val  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

HELD = ["outdoor/fifth", "outdoor/shadyside.central", "outdoor/shadyside.west", "bike/edgewood.back",
        "bike/edgewood.out", "bike/ptbreeze.back", "bike/ptbreeze.out"]
SC_TRAIN = {"clean": .4, "night_s2": .15, "night_s3": .15, "mud_s2": .15, "mud_s3": .15}
SC_HELD = {"clean": .2, **{f"{c}_s{l}": .08 for c in ("night", "rain", "snow", "smoke", "mud") for l in (2, 3)}}
EVERY_TRAIN = 8


def radar_variant(s: str) -> str:
    return "clean" if s == "clean" or s.startswith("night") else s


def camera_variant(s: str) -> str:
    return "tc_" + s


def grt_train() -> list[str]:
    out = []
    for split in ("outdoor", "bike"):
        cfg = yaml.safe_load(open(REPO / f"GRT/nrdk/grt/config/traces/{split}.yaml"))
        out += [f"{split}/{t}" for t in cfg["train"][split]]
    return out


def draw(trace: str, rows: np.ndarray, probs: dict[str, float]) -> np.ndarray:
    names, p = list(probs), np.array(list(probs.values()))
    u = np.array([zlib.crc32(f"{trace}:{r}".encode()) / 2**32 for r in rows])
    return np.array(names)[np.searchsorted(np.cumsum(p / p.sum()), u, side="right").clip(0, len(names) - 1)]


def main() -> None:
    folds = yaml.safe_load(open(REPO / "configs/fusion/folds.yaml"))
    root = DATA / "cache/t2_scale"
    tot = {}
    for trace in grt_train() + HELD:
        if trace in HELD:
            tr, va = split_train_val(TraceCache(DATA / "cache", trace), folds["train_stride"], folds["val_fraction"], folds["val_gap_s"])
            rows = np.array(tr + va)
            split = np.array(["train"] * len(tr) + ["val"] * len(va))
            scen = draw(trace, rows, SC_HELD)
        else:
            n = len(np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy"))
            rows = np.arange(0, n, EVERY_TRAIN)
            split = np.array(["train"] * len(rows))
            scen = draw(trace, rows, SC_TRAIN)
        (root / "assign").joinpath(trace).parent.mkdir(parents=True, exist_ok=True)
        np.savez(root / "assign" / f"{trace}.npz", rows=rows, scen=scen, split=split)
        d = root / "rows" / trace
        d.mkdir(parents=True, exist_ok=True)
        rv = np.array([radar_variant(s) for s in scen])
        for v in np.unique(rv):
            if v == "clean" and trace in HELD:
                continue  # full clean tokens already exist (bev/grt_tokens.py)
            np.save(d / f"{v}.npy", np.sort(rows[rv == v]))
        if trace not in HELD:
            for s in np.unique(scen):
                np.save(d / f"cam_{camera_variant(s)}.npy", np.sort(rows[scen == s]))
        for s in scen:
            tot[s] = tot.get(s, 0) + 1
        print(f"{trace}: {len(rows)} rows " + " ".join(f"{s}:{(scen == s).sum()}" for s in np.unique(scen)), flush=True)
    print("total", sum(tot.values()), tot)


if __name__ == "__main__":
    assert (draw("x", np.arange(1000), {"a": .5, "b": .5}) == "a").mean() > .4
    main()
