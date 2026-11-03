"""Dump the T2 adapter's thresholded BEV occupancy for rows whose radar tokens are cached (clean radar: clean / night
camera rows), in the common fusion_bev layout, so Table 5 (detect/occ_to_boxes.py) can score it. CPU is enough (10/16).

  IQ1M_DATA=.../data_s4 python fusion/token_adapter_dump.py --name t2s_fifth --trace outdoor/fifth --rows clean night_s3
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import functools  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

if not torch.cuda.is_available():  # nrdk's load_weights deserialises CUDA storages; map them to the CPU here
    torch.load = functools.partial(torch.load, map_location="cpu")

from fusion.token_adapter import TokenAdapter, load_unpatch  # noqa: E402
from fusion.token_adapter_scale import Src  # noqa: E402
from iq1m_paths import DATA  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", required=True)
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--rows", nargs="+", default=["clean", "night_s3"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    run = DATA / "results/fusion" / args.name
    thr = json.load(open(run / "test_summary.json"))["threshold"]
    model = TokenAdapter(load_unpatch(args.device)).to(args.device)
    model.load_state_dict(torch.load(run / "adapter.pt", map_location=args.device), strict=False)
    model.eval()
    s = Src(args.trace)
    ts = np.load(DATA / "cache/lidar_bev/clean" / args.trace / "ts.npy")
    n = len(ts)
    for row in args.rows:
        assert row == "clean" or row.startswith("night"), "only clean-radar rows have cached tokens"
        out = DATA / "cache/fusion_bev" / args.name / row / "CR" / args.trace
        out.mkdir(parents=True, exist_ok=True)
        occ = np.lib.format.open_memmap(out / "occ.npy", "w+", np.uint8, (n, 1024, 32))
        with torch.no_grad():
            for i in range(0, n, args.batch):
                idx = range(i, min(n, i + args.batch))
                q = torch.from_numpy(np.stack([s.tokens("clean", r) for r in idx])).float().to(args.device)
                c = torch.from_numpy(np.stack([s.camera("tc_" + row, r) for r in idx])).to(args.device)
                occ[i:i + len(idx)] = np.packbits((model(q, c) > thr).cpu().numpy(), axis=-1)
                if i % (args.batch * 50) == 0:
                    print(f"{row}: {i}/{n}", flush=True)
        occ.flush()
        np.save(out / "ts.npy", ts)
        json.dump({"run": args.name, "row": row, "mode": "CR", "threshold": thr, "frames": n}, open(out / "meta.json", "w"), indent=1)
        print(f"{row}: done -> {out}", flush=True)


if __name__ == "__main__":
    main()
