"""T2 level-B pilot (10/15, Po-Lin "直接幫我開"): inject the camera into GRT's frozen decoder tokens.

GRT-small occ2d ends with decoder tokens [1024, 512] (token k = azimuth patch k // 16, range patch k % 16, each 16 x 16
cells) and a linear `Unpatch` (512 -> 256 logits per patch). Late fusion (g1) combines GRT's *logit map* with the
camera's map; here the camera enters *before* the unpatch, where GRT's evidence is still 512-d per patch:

    c_k   = MLP(camera bits of patch k [256], camera entropy + quality of its 4 coarse columns [16], present [1])
    z     = TransformerEncoderLayer(LayerNorm(q + c))          # one layer of self-attention over the 1024 tokens
    out   = q + W0 z,   W0 zero-initialised                    # at step 0 the output is exactly GRT's
    logit = Unpatch(out)                                       # GRT's own frozen head

Training: fold fifth (6 training traces, the fold's stride and time split), radar = clean decoder tokens, camera =
trained camera tc_{clean, night_s2, night_s3} (training severities), camera dropped with p = 0.35, BCE vs clean
LiDAR GT. One shared logit threshold chosen on the validation frames. Test: outdoor/fifth, rows clean and night S1–S4
(radar is night-proof, so the clean tokens are the right radar input), plus the camera-absent mode. Pre-registered
kill (docs/experiments.md 10/15): clean C+R mean Chamfer not below 0.40 m (g1 0.441) -> stop T2.

  python fusion/token_adapter.py --steps 6000 --out data_s4/results/fusion/t2b_pilot
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "GRT/nrdk/grt"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from eval.polar_chamfer import PolarChamfer2D  # noqa: E402
from fusion.dataset import TraceCache, split_train_val  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

N_AZ, N_RNG, P = 1024, 256, 16
TRAIN = ["outdoor/shadyside.central", "outdoor/shadyside.west", "bike/edgewood.back", "bike/edgewood.out",
         "bike/ptbreeze.back", "bike/ptbreeze.out"]
TEST = "outdoor/fifth"
CAM_TRAIN = ["tc_clean", "tc_night_s2", "tc_night_s3"]
ROWS = {"clean": "tc_clean", "night_s1": "tc_night_s1", "night_s2": "tc_night_s2", "night_s3": "tc_night_s3",
        "night_s4": "tc_night_s4", "cam_absent": None}
FOV = yaml.safe_load(open(REPO / "configs/fov.yaml"))
FOLDS = yaml.safe_load(open(REPO / "configs/fusion/folds.yaml"))
AZ = np.linspace(-90.0, 90.0, N_AZ)
FOVM = (AZ >= FOV["az_min"]) & (AZ <= FOV["az_max"])
RES = 0.08737720774357578  # outdoor and bike range bin (radar.json); checked per trace below


def patches(m: np.ndarray) -> np.ndarray:
    """[..., 1024, 256] -> [..., 1024 tokens, 256] in the token order (az patch major, range patch minor)."""
    s = m.shape[:-2]
    m = m.reshape(*s, N_AZ // P, P, N_RNG // P, P)
    return np.moveaxis(m, -3, -2).reshape(*s, (N_AZ // P) * (N_RNG // P), P * P)


def cam_cols(entropy: np.ndarray, quality: np.ndarray) -> np.ndarray:
    """per-coarse-column camera scores [256] + [3, 256] -> per token [1024, 16] (4 coarse columns per az patch)."""
    f = np.concatenate([entropy[None], quality], 0).astype(np.float32) / 255.0      # [4, 256]
    f = f.reshape(4, N_AZ // P, 4).transpose(1, 0, 2).reshape(N_AZ // P, 16)         # [64 az patches, 16]
    return np.repeat(f, N_RNG // P, axis=0)                                          # [1024, 16]


class Trace:
    def __init__(self, trace: str) -> None:
        c = DATA / "cache"
        self.trace = trace
        self.tok = np.load(c / "grt_tokens/occ2d_small/clean" / trace / "tokens.npy", mmap_mode="r")
        self.gt = np.load(c / "lidar_bev/clean" / trace / "occ.npy", mmap_mode="r")
        ts = np.load(c / "lidar_bev/clean" / trace / "ts.npy")
        assert len(self.tok) == len(self.gt) == len(ts), (trace, len(self.tok), len(self.gt), len(ts))
        self.cam = {}
        rj = json.load(open(DATA / "iq1m" / trace / "radar/radar.json"))
        assert abs(rj["range_resolution"] - RES) < 1e-6, trace

    def camera(self, v: str):
        if v not in self.cam:
            d = DATA / "cache/camera_bev" / v / self.trace
            valid = np.load(d / "valid.npy") if (d / "valid.npy").exists() else None
            self.cam[v] = (np.load(d / "occ.npy", mmap_mode="r"), np.load(d / "entropy.npy", mmap_mode="r"),
                           np.load(d / "quality.npy", mmap_mode="r"), valid)
        return self.cam[v]

    def item(self, i: int, cam: str | None):
        q = np.asarray(self.tok[i])
        gt = np.unpackbits(np.asarray(self.gt[i]), axis=-1, count=N_RNG).astype(np.float32)
        if cam is None:
            c = np.zeros((1024, P * P + 17), np.float32)
        else:
            occ, ent, qual, valid = self.camera(cam)
            if valid is not None and not valid[i]:
                c = np.zeros((1024, P * P + 17), np.float32)
            else:
                bits = np.unpackbits(np.asarray(occ[i]), axis=-1, count=N_RNG).astype(np.float32)
                bits[~FOVM] = 0.0
                c = np.concatenate([patches(bits), cam_cols(np.asarray(ent[i]), np.asarray(qual[i])),
                                    np.ones((1024, 1), np.float32)], 1)
        return torch.from_numpy(q), torch.from_numpy(c), torch.from_numpy(gt)


class TrainSet(Dataset):
    def __init__(self, traces: dict[str, Trace], items: list[tuple[str, int]], drop_p: float, seed: int = 0) -> None:
        self.t, self.items, self.drop_p = traces, items, drop_p
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int):
        tr, i = self.items[k]
        r = np.random.default_rng((k * 7919 + int(time.time_ns() % 1_000_003)) % 2**32)
        cam = None if r.random() < self.drop_p else CAM_TRAIN[r.integers(len(CAM_TRAIN))]
        return self.t[tr].item(i, cam)


class FixedSet(Dataset):
    def __init__(self, trace: Trace, idx: np.ndarray, cam: str | None) -> None:
        self.t, self.idx, self.cam = trace, idx, cam

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int):
        return self.t.item(int(self.idx[k]), self.cam)


class TokenAdapter(nn.Module):
    def __init__(self, unpatch: nn.Module, d: int = 512, heads: int = 8, ff: int = 1024) -> None:
        super().__init__()
        self.cam = nn.Sequential(nn.Linear(P * P + 17, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)
        self.block = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.unpatch = unpatch
        for p in self.unpatch.parameters():
            p.requires_grad_(False)

    def forward(self, q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        z = self.block(self.norm(q + self.cam(c)))
        return self.unpatch(q + self.out(z))[:, 0, 0, :, :, 0]          # [B, 1024, 256] logits


def load_unpatch(device: str) -> nn.Module:
    import hydra
    from nrdk.framework import Result
    r = Result(str(DATA / "iq1m-checkpoints/occ2d/small"))
    cfg = r.config()
    m = hydra.utils.instantiate(cfg["lightningmodule"], transforms=hydra.utils.instantiate(cfg["transforms"]))
    m.load_weights(r.best)
    u = m.model.decoder["occ2d"].unpatch.to(device).eval()
    del m
    return u


def chamfer_m(logit: torch.Tensor, gt: torch.Tensor, thr: float, metric) -> np.ndarray:
    fov = torch.from_numpy(FOVM).to(logit.device)[None, :, None]
    p = (logit > thr) & fov
    g = (gt > 0.5) & fov
    return metric(p, g).cpu().numpy() * RES


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--drop-p", type=float, default=0.35)
    ap.add_argument("--val-frames", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(DATA / "results/fusion/t2b_pilot"))
    ap.add_argument("--name", default="t2b_pilot")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dev = args.device

    traces = {t: Trace(t) for t in TRAIN}
    items, val = [], []
    for t in TRAIN:
        tr, va = split_train_val(TraceCache(DATA / "cache", t), FOLDS["train_stride"], FOLDS["val_fraction"], FOLDS["val_gap_s"])
        items += [(t, int(i)) for i in tr]
        val += [(t, int(i)) for i in va]
    rng = np.random.default_rng(0)
    val = [val[k] for k in rng.permutation(len(val))[:args.val_frames]]
    print(f"train items {len(items)}, val frames {len(val)}", flush=True)

    model = TokenAdapter(load_unpatch(dev)).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    loader = DataLoader(TrainSet(traces, items, args.drop_p), batch_size=args.batch, shuffle=True, drop_last=True,
                        num_workers=args.workers, persistent_workers=True)
    bce = nn.BCEWithLogitsLoss()
    step, t0, log = 0, time.perf_counter(), open(out / "log.jsonl", "w")
    while step < args.steps:
        for q, c, g in loader:
            q, c, g = q.to(dev).float(), c.to(dev), g.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(q, c)
            loss = bce(logit.float(), g)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0:
                rec = {"step": step, "loss": float(loss), "it_s": step / (time.perf_counter() - t0)}
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(rec, flush=True)
            if step >= args.steps:
                break
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("unpatch.")}, out / "adapter.pt")

    # threshold on validation (shared, rows: clean + night S2 / S3 camera, and camera absent)
    model.eval()
    metric = PolarChamfer2D(mode="chamfer")
    thrs = np.arange(-6.0, 2.01, 0.5)
    by_trace: dict[str, list[int]] = {}
    for t, i in val:
        by_trace.setdefault(t, []).append(i)
    vals = []
    with torch.no_grad():
        for cam in ["tc_clean", "tc_night_s2", "tc_night_s3", None]:
            for t, idx in by_trace.items():
                for q, c, g in DataLoader(FixedSet(traces[t], np.asarray(idx), cam), batch_size=16, num_workers=args.workers):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(q.to(dev).float(), c.to(dev)).float()
                    g = g.to(dev)
                    vals.append(np.stack([chamfer_m(lg, g, th, metric) for th in thrs], 1))
    vm = np.concatenate(vals).mean(0)
    thr = float(thrs[int(np.argmin(vm))])
    json.dump({"thresholds": thrs.tolist(), "val_mean_m": vm.tolist(), "chosen": thr}, open(out / "threshold_val.json", "w"), indent=1)
    print(f"validation threshold {thr} (mean {vm.min():.3f} m)", flush=True)

    # test on fifth
    T = Trace(TEST)
    ts = np.load(DATA / "cache/lidar_bev/clean" / TEST / "ts.npy")
    res = {}
    with torch.no_grad():
        for row, cam in ROWS.items():
            ch = []
            for q, c, g in DataLoader(FixedSet(T, np.arange(len(ts)), cam), batch_size=16, num_workers=args.workers):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(q.to(dev).float(), c.to(dev)).float()
                ch.append(chamfer_m(lg, g.to(dev), thr, metric))
            ch = np.concatenate(ch)
            d = DATA / "results/chamfer" / f"{args.name}_{row}_CR" / TEST
            d.mkdir(parents=True, exist_ok=True)
            np.savez(d / "metrics.npz", chamfer_m=ch, ts=ts)
            res[row] = {"mean": float(ch.mean()), "median": float(np.median(ch))}
            print(f"TEST {row:10s} mean {ch.mean():.3f} median {np.median(ch):.3f}", flush=True)
    json.dump({"threshold": thr, "test": res, "steps": args.steps, "drop_p": args.drop_p}, open(out / "test_summary.json", "w"), indent=2)


if __name__ == "__main__":
    a = np.arange(1024 * 256).reshape(1024, 256)
    pa = patches(a)
    assert pa[1, 0] == a[0, 16] and pa[16, 0] == a[16, 0] and pa[0, 17] == a[1, 1], "token order"
    main()
