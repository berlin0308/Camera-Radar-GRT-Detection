"""EXPLORATORY D-lite training (design section 11), CPU: the residual head on the clean validation frames of fifth's split (stored C+R-CFAR logits, stored GRT maps), gate open.

Train on shadyside.central + ptbreeze.back, early stopping by the BCE of ptbreeze.out; Track A's BCE (pos_weight 2.13), Adam 2e-3, batches of 4, up to 30 epochs, seed 0. Writes <out>/dlite_head.pt
and <out>/dlite_train.json. Threads: --threads (default 8). No GPU.

  python -m explore.gate.dlite_train --out <dir> [--epochs 30]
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

from explore.gate.dlite import POS_WEIGHT, VAL_TRACES, Head, val_frames  # noqa: E402


def cat(traces: list) -> tuple:
    parts = [val_frames(t) for t in traces]
    return tuple(np.concatenate([p[i] for p in parts]) for i in (1, 2, 3))


def bce(logit: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.binary_cross_entropy_with_logits(logit, gt.float(), pos_weight=torch.tensor(POS_WEIGHT), reduction="mean")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ztr, gtr, mtr = cat(VAL_TRACES["train"])
    zse, gse, mse = cat(VAL_TRACES["select"])
    print(f"train {len(ztr)} frames, select {len(zse)} frames, loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    net = Head()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    rng = np.random.default_rng(0)
    T = lambda x: torch.from_numpy(x)  # noqa: E731

    @torch.no_grad()
    def held() -> float:
        net.eval()
        return float(np.mean([bce(net(T(zse[i:i + 8]), T(gse[i:i + 8])), T(mse[i:i + 8])).item() for i in range(0, len(zse), 8)]))

    base = float(np.mean([bce(T(zse[i:i + 8]), T(mse[i:i + 8])).item() for i in range(0, len(zse), 8)]))
    best, best_state, log = held(), {k: v.clone() for k, v in net.state_dict().items()}, []
    print(f"held-out BCE: base {base:.4f}, untrained head {best:.4f}", flush=True)
    for ep in range(1, a.epochs + 1):
        net.train()
        order = rng.permutation(len(ztr))
        loss = 0.0
        for i in range(0, len(order), 4):
            b = order[i:i + 4]
            opt.zero_grad()
            l = bce(net(T(ztr[b]), T(gtr[b])), T(mtr[b]))
            l.backward()
            opt.step()
            loss += l.item() * len(b)
        h = held()
        log.append({"epoch": ep, "train_bce": loss / len(order), "held_bce": h})
        print(f"epoch {ep}: train {loss / len(order):.4f} held-out {h:.4f} ({time.perf_counter() - t0:.0f} s)", flush=True)
        if h < best:
            best, best_state = h, {k: v.clone() for k, v in net.state_dict().items()}
    torch.save(best_state, a.out / "dlite_head.pt")
    json.dump({"base_held_bce": base, "best_held_bce": best, "best_epoch": int(np.argmin([x["held_bce"] for x in log]) + 1) if min(x["held_bce"] for x in log) <= best else 0,
               "log": log, "train_frames": int(len(ztr)), "select_frames": int(len(zse)), "seconds": time.perf_counter() - t0}, open(a.out / "dlite_train.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
