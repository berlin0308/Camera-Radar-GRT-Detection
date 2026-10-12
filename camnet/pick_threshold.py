"""Choose the camera model's logit threshold on the validation traces (wider scan than training).

  python camnet/pick_threshold.py --run tc_v1 --device cuda:0
Updates <root>/results/camnet/<run>/config.json: threshold, best_val_chamfer_m, threshold_scan.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from eval.polar_chamfer import PolarChamfer2D  # noqa: E402  (nrdk's metric, chunked: same values, no OOM)
from torch.utils.data import DataLoader  # noqa: E402

from camnet.data import FOV_COLS, CamBevSet, TraceFrames  # noqa: E402
from camnet.model import CamBEV  # noqa: E402
from camnet.train import VAL_TRACES  # noqa: E402
from iq1m_paths import DATA  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="tc_v1")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--frames", type=int, default=2000)
    args = p.parse_args()
    run_dir = DATA / "results/camnet" / args.run
    device = torch.device(args.device)
    model = CamBEV(n_az=len(FOV_COLS), pretrained=False).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()
    traces = {t: TraceFrames(t) for t in VAL_TRACES if (DATA / "cache/lidar_bev/clean" / t / "ts.npy").exists()}
    items = [(t, int(i)) for t, tf in traces.items() for i in tf.rows("cyl")]
    items = items[::max(1, len(items) // args.frames)][:args.frames]
    loader = DataLoader(CamBevSet(traces, items), batch_size=32, num_workers=12)
    thresholds = np.arange(-6.0, 3.01, 0.5)
    metric = PolarChamfer2D(mode="chamfer")
    cham = {float(t): [] for t in thresholds}
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(x).float()
            for t in thresholds:
                cham[float(t)].append(metric(z > float(t), y).cpu().numpy())
    scan = {str(t): float(np.concatenate(v).mean() * 0.0874) for t, v in cham.items()}
    best = min(scan, key=scan.get)
    cfg = json.load(open(run_dir / "config.json"))
    cfg |= {"threshold": float(best), "best_val_chamfer_m": scan[best], "threshold_scan_m": scan,
            "threshold_frames": len(items)}
    json.dump(cfg, open(run_dir / "config.json", "w"), indent=2)
    print(json.dumps({k: round(v, 3) for k, v in scan.items()}))
    print(f"threshold logit > {best}: val Chamfer {scan[best]:.3f} m on {len(items)} frames")


if __name__ == "__main__":
    main()
