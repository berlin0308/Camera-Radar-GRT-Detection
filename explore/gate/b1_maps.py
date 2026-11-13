"""B1 GRT maps (design section 9): GRT's occ2d map with the per-bin noise-floor normaliser, on the gated rows only (GPU).

For every radar variant and development test trace, the rows whose gate cue g_near (explore.gate.b1_gate) exceeds tau (b1/gate.json) get GRT's map computed from the
variant's degraded I/Q after the normaliser (explore.gate.b1_spectrum.ExploreSpectrum: the v3.2 degradation, then `bin` normalisation to the frozen b1/ref.npz), written as
`floor(sigmoid x 255)` like bev/grt_to_bev.py, into the B1 stores' sparse prob.npy. `--check N` instead recomputes N gated rows WITHOUT the normaliser and compares them with the
stored v3.2 maps (the pipeline check: expect at most 2 levels difference in about 2% of cells, float precision). Final folds are refused.

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 JAXTYPING_DISABLE=1 IQ1M_STRIDE=4 python -m explore.gate.b1_maps --device cuda:0 [--variant ...] [--traces ...] [--check 64]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))

import numpy as np  # noqa: E402

from explore.gate.b1_gate import VARIANTS  # noqa: E402
from explore.gate.b1_store import B1, DEV_TRACES, prob_path, sparse_prob  # noqa: E402
from explore.gate.paths import V4, refuse_final  # noqa: E402
from iq1m_paths import DATA, STRIDE  # noqa: E402


def gated_rows(variant: str, trace: str, tau: float) -> tuple:
    z = np.load(B1 / "gate" / variant / (trace.replace("/", "_") + ".npz"))
    sel = z["g_near"] > tau
    return z["rows"][sel], int(len(z["rows"]))


def main() -> None:
    import hydra
    import optree
    import torch
    from abstract_dataloader.generic import DatasetMeta
    from nrdk.framework import Result
    from torch.utils.data import Subset

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", nargs="+", default=VARIANTS)
    p.add_argument("--traces", nargs="+", default=DEV_TRACES)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--check", type=int, default=0, help="N gated rows without the normaliser vs the stored maps, nothing written")
    a = p.parse_args()
    assert STRIDE == 4
    tau = json.load(open(B1 / "gate.json"))["tau_db"]
    ckpt = str(DATA / "iq1m-checkpoints/occ2d/small")
    result = Result(ckpt)
    base_cfg = result.config()
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    t_all = time.perf_counter()
    model = None
    for v in a.variant:
        cond, lvl = ("none", 0) if v == "clean" else (v.rsplit("_s", 1)[0], int(v.rsplit("_s", 1)[1]))
        for t in a.traces:
            refuse_final(t)
            rows, n_all = gated_rows(v, t, tau)
            meta_f = prob_path(v, t).parent / "b1_meta.json"
            if len(rows) == 0 or (not a.check and meta_f.exists()):
                print(f"{v} {t}: {len(rows)} of {n_all} gated, {'skip' if len(rows) else 'nothing to do'}", flush=True)
                continue
            if a.check:
                rows = rows[:a.check]
            cfg = base_cfg
            cfg["meta"]["dataset"] = str(DATA / "iq1m")
            cfg["datamodule"]["batch_size"], cfg["datamodule"]["num_workers"] = a.batch, a.workers
            rsp = cfg["transforms"]["sample"]["rsp"]["transform"]
            rsp["_target_"] = "explore.gate.b1_spectrum.ExploreSpectrum"         # GRT's rsp / rep arguments stay as the checkpoint's config has them
            rsp.update({"condition": cond, "level": lvl, "keep": "all", "norm": "none" if a.check else "bin", "ref": str(B1 / "ref.npz")})
            transforms = hydra.utils.instantiate(cfg["transforms"])
            if model is None:
                model = hydra.utils.instantiate(cfg["lightningmodule"], transforms=transforms)
                model.load_weights(result.best)
                model = model.to(a.device).eval()
            datamodule = hydra.utils.instantiate(cfg["datamodule"], transforms=transforms)
            ds = hydra.utils.instantiate(cfg["datamodule"]["dataset"])(paths=[os.path.join(cfg["meta"]["dataset"], t)])
            loader = datamodule.dataloader(DatasetMeta(Subset(ds, [int(r) * STRIDE for r in rows]), meta={"train": False, "split": "test"}), mode="test")
            out = np.zeros((len(rows), 1024, 256), np.uint8)
            i, t0 = 0, time.perf_counter()
            with torch.no_grad():
                for batch in loader:
                    batch = optree.tree_map(lambda x: x.to(a.device), batch)
                    logit = model(model.transform(batch))["occ2d"][:, 0]
                    b = logit.shape[0]
                    out[i:i + b] = (torch.sigmoid(logit) * 255).to(torch.uint8).cpu().numpy()
                    i += b
            assert i == len(rows), (i, len(rows))
            if a.check:
                src = np.load((DATA / "cache/radar_bev/clean" if v == "clean" else V4 / "cache/radar_bev" / v) / t / "prob.npy", mmap_mode="r")
                d = np.abs(out.astype(int) - np.stack([np.asarray(src[int(r)]) for r in rows]).astype(int))
                print(f"check {v} {t}: {len(rows)} rows, max |diff| {int(d.max())} levels, cells with diff > 0: {100 * (d > 0).mean():.2f}%, > 2: {100 * (d > 2).mean():.3f}%", flush=True)
                continue
            arr = sparse_prob(v, t)
            arr[rows] = out
            arr.flush()
            del arr
            json.dump({"variant": v, "trace": t, "gated_rows": int(len(rows)), "rows_total": n_all, "tau_db": tau, "normaliser": "bin", "ref": str(B1 / "ref.npz"), "ckpt": ckpt,
                       "checkpoint_file": result.best, "code_commit": commit, "seconds": round(time.perf_counter() - t0, 1)}, open(meta_f, "w"), indent=1)
            np.save(prob_path(v, t).parent / "gated_rows.npy", rows)
            print(f"{v} {t}: {len(rows)} of {n_all} rows gated, {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"B1 MAPS DONE in {time.perf_counter() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
