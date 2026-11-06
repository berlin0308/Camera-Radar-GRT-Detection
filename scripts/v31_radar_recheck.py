"""Protocol v3.1: the pick behind `prob >= 3/255` (eval/radar_threshold.py, 10/02) again on the corrected validation frames, development traces only.

Same frame recipe (folds_s4 stride, up to 1,000 frames) and the 8 variants of the stored `chosen_over`. 2/255 and 1/255 are added as a validation-only sensitivity:
the stored grid's lowest value is 0.01, so a curve that keeps falling returns it. Nothing here chooses anything (docs/designs/baselines-clean-split.md).

  python scripts/v31_radar_recheck.py <out.json>
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from eval.polar_chamfer import PolarChamfer2D  # noqa: E402
from fusion.dataset import Item, TraceCache, fov_columns, split_train_val  # noqa: E402
from fusion.dev_split import dev_train_traces  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

THR = [0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 2 / 255, 1 / 255]
STORED_GRID = THR[:8]
VAR = ["clean", "mud_s2", "rain_s2", "rain_s3", "smoke_s2", "smoke_s3", "snow_s2", "snow_s3"]


def main() -> None:
    folds = yaml.safe_load(open(REPO / "configs/fusion/folds_s4.yaml"))
    fc = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    fov = torch.from_numpy(fov_columns(fc["az_min"], fc["az_max"])).to(dev)
    metric = PolarChamfer2D(mode="chamfer")
    out = {}
    for fold in ("fifth", "shadyside.central", "ptbreeze"):
        tr = dev_train_traces(folds["locations"], fold)
        caches = {t: TraceCache(DATA / "cache", t) for t in tr}
        items = []
        for t in tr:
            _, va = split_train_val(caches[t], folds["train_stride"], folds["val_fraction"], folds["val_gap_s"])
            items += [Item(t, i) for i in va]
        items = items[::max(1, len(items) // 1000)][:1000]
        res = {t: json.load(open(DATA / "iq1m" / t / "radar/radar.json"))["range_resolution"] for t in tr}
        table = {}
        for v in VAR:
            bins = {x: [] for x in THR}
            for k in range(0, len(items), 32):
                b = items[k:k + 32]
                prob = torch.from_numpy(np.stack([caches[i.trace].read("radar", v, i.index) for i in b])).to(dev)
                gt = torch.from_numpy(np.stack([caches[i.trace].target(i.index) for i in b])).to(dev) & fov[None, :, None]
                rr = torch.tensor([res[i.trace] for i in b])
                for x in THR:
                    bins[x].append(metric((prob > x) & fov[None, :, None], gt).cpu() * rr)
            table[v] = {str(x): float(torch.cat(bins[x]).mean()) for x in THR}
        grand = {str(x): float(np.mean([table[v][str(x)] for v in VAR])) for x in THR}
        stored = {str(x): grand[str(x)] for x in STORED_GRID}
        out[fold] = {"frames": len(items), "traces": tr, "by_variant": table, "mean_over_variants": grand, "argmin_stored_grid": min(stored, key=stored.get), "argmin_with_sensitivity": min(grand, key=grand.get)}
        print(fold, len(items), {k[:7]: round(v, 4) for k, v in grand.items()}, "stored grid argmin", out[fold]["argmin_stored_grid"], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
