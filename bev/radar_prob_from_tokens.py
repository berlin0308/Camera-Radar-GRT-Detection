"""GRT radar prob maps on the assigned rows of GRT's training traces, from the cached T2 decoder tokens (10/17).

Protocol v1 trains g1 on T2's assigned frames, so it needs radar_bev/<variant>/<trace>/prob.npy where only tokens exist
(cache/grt_tokens/occ2d_small/scale/<variant>/<trace>/{tokens,rows}.npy). prob = uint8(sigmoid(unpatch(tokens)) * 255)
with GRT's own frozen unpatch, as bev/grt_to_bev.py stores it (checked 10/17: max |diff| 1 level on <= 0.02 % of cells).
Writes a full-length prob.npy (only the assigned rows are written; sparse on the NAS), valid.npy (True on those rows),
ts.npy (= the GT's radar timestamps) and meta.json. Skips a trace whose meta.json exists.

  python bev/radar_prob_from_tokens.py --variants clean mud_s2 mud_s3
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fusion.token_adapter import load_unpatch  # noqa: E402
from iq1m_paths import DATA  # noqa: E402
from scripts.t2_scale_assign import grt_train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variants", nargs="+", default=["clean", "mud_s2", "mud_s3"])
    ap.add_argument("--traces", nargs="+", default=None)
    args = ap.parse_args()
    u = load_unpatch("cuda:0")
    for v in args.variants:
        for t in args.traces or grt_train():
            out = DATA / "cache/radar_bev" / v / t
            if (out / "meta.json").exists():
                continue
            src = DATA / "cache/grt_tokens/occ2d_small/scale" / v / t
            tok, rows = np.load(src / "tokens.npy", mmap_mode="r"), np.load(src / "rows.npy")
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
            assert not (out / "prob.npy").exists() or not (out / "ts.npy").exists(), f"{out}: a full cache exists"
            out.mkdir(parents=True, exist_ok=True)
            prob = np.lib.format.open_memmap(out / "prob.npy", "w+", np.uint8, (len(ts), 1024, 256))
            with torch.no_grad():
                for i in range(0, len(rows), 64):
                    q = torch.from_numpy(np.asarray(tok[i:i + 64])).cuda().float()
                    prob[rows[i:i + 64]] = (torch.sigmoid(u(q)[:, 0, 0, :, :, 0]) * 255).to(torch.uint8).cpu().numpy()
            prob.flush()
            valid = np.zeros(len(ts), bool)
            valid[rows] = True
            np.save(out / "valid.npy", valid)
            np.save(out / "ts.npy", ts)
            json.dump({"source": str(src), "rows": int(len(rows)), "unpatch": "occ2d/small frozen", "note": "assigned rows only"},
                      open(out / "meta.json", "w"), indent=1)
            print(f"{v} {t}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
