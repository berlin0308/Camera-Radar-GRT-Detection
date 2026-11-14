"""CPU re-inference of the stored R-tok / R-logits / R-map heads on a fold's det-v1 test rows (clean radar), saving the decoded detections.

Why: eval/rtok_report.py keeps detections in memory only, so per-detection failure analysis needs them again. This is the same model, rows and
`detect.rtok.infer` decode as `detect/rtok.py score`, run on CPU (fp32, no bf16 autocast) so it takes no GPU. Existing code is imported, not edited.
Output: $IQ1M_DATA/explore/model-next/dets/clean_<fold>_s<seed>.pkl = {"dets": {kind: {(trace, row): [(group, score, x, y, l, w, yaw)]}}, "nms": {kind: {group: r}}}
the same layout as results/det_v1/rtok/weather/dets/*.pkl.

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 nice -n 19 python analysis/model_next/infer_clean_cpu.py --fold fifth --seed 0 [--limit 64]
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

torch.set_num_threads(8)
from detect import rtok as R  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

OUT = DATA / "explore/model-next/dets"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--kinds", nargs="+", default=list(R.KINDS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    fr = R.fold_rows(a.fold)
    R.check_alignment(fr)
    keys = fr["test"][:a.limit] if a.limit else fr["test"]
    path = OUT / f"clean_{a.fold}_s{a.seed}.pkl"
    out = pickle.load(open(path, "rb")) if path.exists() and not a.limit else {"dets": {}, "nms": {}, "fold": a.fold, "seed": a.seed, "n_rows": len(keys)}   # merge: kinds are added one run at a time
    for kind in a.kinds:
        if kind in out["dets"]:
            continue
        d = R.OUT / R.run_name(kind, a.fold, a.seed, False)
        model = R.build(kind, "cpu")
        model.load_state_dict(torch.load(d / "head.pt", map_location="cpu"))
        model.eval()
        out["nms"][kind] = {g: json.load(open(d / "selection.json"))["selection"][g]["nms"] for g in ("vru", "vehicle")}
        t0 = time.perf_counter()
        out["dets"][kind] = {}
        for k0 in range(0, len(keys), 32):
            chunk = keys[k0:k0 + 32]
            # detect.rtok.infer autocasts to cuda bf16; on CPU tensors that is a no-op, so fp32
            out["dets"][kind].update(zip(chunk, R.infer(model, kind, chunk, "cpu", bs=32)))
        print(f"{a.fold} s{a.seed} {kind}: {len(keys)} rows in {time.perf_counter() - t0:.0f} s", flush=True)
        if not a.limit:
            OUT.mkdir(parents=True, exist_ok=True)
            pickle.dump(out, open(path, "wb"))


if __name__ == "__main__":
    main()
