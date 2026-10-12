"""Train the camera -> polar BEV model on GRT's *training* traces (clean images only).

Same supervision as GRT's `occ2d` (LiDAR BEV ground truth, nrdk's Occupancy2D loss), same split:
GRT/nrdk/grt/config/traces/{outdoor,bike}.yaml `train` lists; the 7 held-out test traces are never
read. Four training traces are kept for validation (early stopping, model selection).
Frames: every `--every`-th GT row of the data root (IQ1M_DATA; the subset root holds 5 Hz).

  python camnet/train.py --run tc_v1 --device cuda:0
Output: <root>/results/camnet/<run>/{best.pt, log.jsonl, config.json}
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from eval.polar_chamfer import PolarChamfer2D  # noqa: E402  (nrdk's metric, chunked: same values, no OOM)
from nrdk.objectives import Occupancy2D  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from camnet.data import FOV_COLS, CamBevSet, TraceFrames  # noqa: E402
from camnet.model import CamBEV  # noqa: E402
from fusion.train import objective_loss  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

VAL_TRACES = ["outdoor/oakland.wpsbc", "outdoor/schenley", "bike/sqhill.back", "bike/sqhill.out"]


def grt_train_traces() -> list[str]:
    out = []
    for split in ("outdoor", "bike"):
        cfg = yaml.safe_load(open(REPO / f"GRT/nrdk/grt/config/traces/{split}.yaml"))
        out += [f"{split}/{t}" for t in cfg["train"][split]]
    return out


THRESHOLDS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]


@torch.no_grad()
def validate(model, objective, loader, device):
    """-> (val loss, {logit threshold: mean Chamfer in bins}). The threshold that minimises the
    validation Chamfer is the model's operating point (GRT's radar uses logit > 0; an image model's
    evidence is weaker, so its threshold is a hyper-parameter chosen on validation traces only)."""
    model.eval()
    metric = PolarChamfer2D(mode="chamfer")
    losses, cham = [], {t: [] for t in THRESHOLDS}
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(x)
        losses.append(objective_loss(objective, z, y).item())
        for t in THRESHOLDS:
            cham[t].append(metric(z.float() > t, y).cpu().numpy())
    model.train()
    return float(np.mean(losses)), {t: float(np.concatenate(v).mean()) for t, v in cham.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--every", type=int, default=1, help="use every k-th extracted frame")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--positive-weight", type=float, default=4.0,
                   help="BCE weight of occupied cells. GRT's occ2d objective (positive weight 1, 90% BCE, "
                        "cylindrical range weighting = far, almost always empty cells weigh most) lets an "
                        "image model collapse to 'nothing is occupied' (val Chamfer 2.9 -> 6.8 m in run 1, "
                        "again with weight 8 in run 2); so: weight 16, half Dice, no range weighting")
    p.add_argument("--bce-weight", type=float, default=0.7)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-frames", type=int, default=1200)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--resume", action="store_true", help="skip if <run>/trained.ok exists")
    args = p.parse_args()
    run_dir = DATA / "results/camnet" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and (run_dir / "trained.ok").exists():
        print("already trained:", run_dir)
        return
    torch.manual_seed(0)
    device = torch.device(args.device)

    traces = {}
    for t in grt_train_traces():
        if (DATA / "cache/lidar_bev/clean" / t / "ts.npy").exists():
            traces[t] = TraceFrames(t)
    missing = sorted(set(grt_train_traces()) - set(traces))
    # frames extracted by camnet/extract_frames.py (every 2nd row of the subset root by default)
    train_items = [(t, int(i)) for t, tf in traces.items() if t not in VAL_TRACES
                   for i in tf.rows("cyl")[::args.every]]
    val_items = [(t, int(i)) for t in VAL_TRACES if t in traces for i in traces[t].rows("cyl")[::args.every]]
    val_items = val_items[::max(1, len(val_items) // args.val_frames)][:args.val_frames]
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    header = {"run": args.run, "train_traces": [t for t in traces if t not in VAL_TRACES],
              "val_traces": VAL_TRACES, "missing_traces": missing, "train_frames": len(train_items),
              "val_frames": len(val_items), "args": vars(args), "commit": commit,
              "degradation_in_training": "none (clean images only)"}
    json.dump(header, open(run_dir / "config.json", "w"), indent=2)
    print(json.dumps({k: header[k] for k in ("train_frames", "val_frames", "missing_traces")}), flush=True)

    loader = DataLoader(CamBevSet(traces, train_items, flip=True), batch_size=args.batch, shuffle=True,
                        drop_last=True, num_workers=args.workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(CamBevSet(traces, val_items), batch_size=32, num_workers=args.workers)
    model = CamBEV(n_az=len(FOV_COLS)).to(device)
    backbone = [q for n, q in model.named_parameters() if n.split(".")[0] in ("stem", "l1", "l2", "l3")]
    rest = [q for n, q in model.named_parameters() if n.split(".")[0] not in ("stem", "l1", "l2", "l3")]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.lr / 3}, {"params": rest, "lr": args.lr}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr / 3, args.lr], total_steps=args.steps)
    objective = Occupancy2D(range_weighted=False, positive_weight=args.positive_weight,
                            bce_weight=args.bce_weight)
    print(f"params: {sum(q.numel() for q in model.parameters()) / 1e6:.1f} M", flush=True)

    log = open(run_dir / "log.jsonl", "w")
    best, bad, step, start = float("inf"), 0, 0, time.perf_counter()
    while step < args.steps:
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(x)
            loss = objective_loss(objective, z, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                log.write(json.dumps({"step": step, "loss": loss.item()}) + "\n")
            if step % args.val_every == 0 or step == args.steps:
                val, cham = validate(model, objective, val_loader, device)
                thr = min(cham, key=cham.get)
                rate = step / (time.perf_counter() - start)
                print(f"step {step}/{args.steps} loss {loss.item():.4f} val {val:.4f} val chamfer "
                      f"{cham[thr] * 0.0874:.3f} m at logit > {thr} (at 0: {cham[0.0] * 0.0874:.3f}) "
                      f"({rate:.1f} it/s)", flush=True)
                log.write(json.dumps({"step": step, "val_loss": val, "val_chamfer_bins": cham}) + "\n")
                log.flush()
                if cham[thr] < best:  # model selection by the metric, not the loss
                    best, bad = cham[thr], 0
                    torch.save(model.state_dict(), run_dir / "best.pt")
                    header["threshold"] = thr
                    header["best_val_chamfer_m"] = cham[thr] * 0.0874
                    json.dump(header, open(run_dir / "config.json", "w"), indent=2)
                else:
                    bad += 1
                if bad >= args.patience:
                    step = args.steps
            if step >= args.steps:
                break
    (run_dir / "trained.ok").write_text(f"best val chamfer {best * 0.0874:.3f} m at logit > {header.get('threshold')}\n")
    print("done:", (run_dir / "trained.ok").read_text())


if __name__ == "__main__":
    main()
