"""R-tok detections on the cache rows next to each det-v1 test row (offsets given in cache rows; one cache row = 0.2 s, test rows are 4 rows = 0.8 s apart).

Needed by temporal_rescore.py for a 0.2 s late-fusion counterfactual. CPU only, fp32, same head and decode as infer_clean_cpu.py. Dev folds only
(detect.rtok.fold_rows). Output: $IQ1M_DATA/explore/model-next/dets/nb_<fold>_s<seed>.pkl = {"dets": {(trace, row): [det]}, "nms": {group: r}}.

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 nice -n 19 python analysis/model_next/infer_neighbours_cpu.py --fold fifth --seed 0 --offsets -1 1
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(8)
from detect import rtok as R  # noqa: E402
from iq1m_paths import DATA  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offsets", type=int, nargs="+", default=[-1, 1])
    a = ap.parse_args()
    keys = R.fold_rows(a.fold)["test"]
    have = set(keys)
    need = set()
    for t, r in keys:
        n = len(np.load(R.TOK_DIR / "clean" / t / "ts.npy"))
        for o in a.offsets:
            if 0 <= r + o < n and (t, r + o) not in have:
                need.add((t, r + o))
    need = sorted(need)
    d = R.OUT / R.run_name("rtok", a.fold, a.seed, False)
    model = R.build("rtok", "cpu")
    model.load_state_dict(torch.load(d / "head.pt", map_location="cpu"))
    model.eval()
    nms = {g: json.load(open(d / "selection.json"))["selection"][g]["nms"] for g in ("vru", "vehicle")}
    out, t0 = {}, time.perf_counter()
    for k0 in range(0, len(need), 32):
        chunk = need[k0:k0 + 32]
        out.update(zip(chunk, R.infer(model, "rtok", chunk, "cpu", bs=32)))
    pickle.dump({"dets": out, "nms": nms, "offsets": a.offsets}, open(DATA / f"explore/model-next/dets/nb_{a.fold}_s{a.seed}.pkl", "wb"))
    print(f"{a.fold}: {len(need)} neighbour rows in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
