"""T2 scale-up (10/15, Po-Lin "照著計畫排"): the decoder-token adapter of fusion/token_adapter.py trained on ≈ 5×
the data, with radar degradations, on one leave-one-location-out fold, then tested live on the fold's traces.

Training frames (scripts/t2_scale_assign.py): GRT's 35 training traces at every 8th GT row (scenarios clean / night /
mud; their camera has no depth cache) + the held-out traces outside the fold (fold train split; all scenarios). Each
frame has one scenario: the radar tokens come from GRT run on I/Q degraded by that scenario (bev/grt_tokens_rows.py;
clean tokens of the held-out traces from bev/grt_tokens.py), the camera from the trained camera on the same scenario.
Camera dropped with p = 0.35. Threshold: one logit threshold on the fold's validation rows (held-out traces only:
GRT has not seen them, so the threshold is not set on in-sample radar). Test: every GT row of the fold's test traces,
GRT run live under each radar variant, rows clean / night S1–S4 / rain / snow / smoke / mud S1–S4 and camera absent;
per-frame Chamfer to results/chamfer/<name>_<row>_CR/<trace>/metrics.npz (same layout as every other run).

  python fusion/token_adapter_scale.py --fold fifth --name t2s_fifth
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bev"))

import numpy as np  # noqa: E402
import optree  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from bev.grt_tokens_rows import load_grt, rows_loader  # noqa: E402
from eval.polar_chamfer import PolarChamfer2D  # noqa: E402
from fusion.token_adapter import FOVM, N_RNG, P, TokenAdapter, cam_cols, chamfer_m, load_unpatch, patches  # noqa: E402
from fusion.dev_split import FINAL_TRACES, refuse_final  # noqa: E402
from iq1m_paths import DATA  # noqa: E402
from scripts.t2_scale_assign import HELD, grt_train, radar_variant  # noqa: E402

FOLDS = yaml.safe_load(open(REPO / "configs/fusion/folds.yaml"))
TEST_RADAR = ["clean"] + [f"{c}_s{l}" for c in ("rain", "snow", "smoke", "mud") for l in (1, 2, 3, 4)]
NO_CAM = np.zeros((1024, P * P + 17), np.float32)


class Src:
    """One trace: GT, camera caches, and the token files of every radar variant it has."""

    def __init__(self, trace: str) -> None:
        refuse_final(trace)
        c = DATA / "cache"
        self.trace = trace
        self.gt = np.load(c / "lidar_bev/clean" / trace / "occ.npy", mmap_mode="r")
        self.tok, self.cam = {}, {}

    def tokens(self, rv: str, row: int) -> np.ndarray:
        if rv not in self.tok:
            if rv == "clean" and self.trace in HELD:
                self.tok[rv] = (None, np.load(DATA / "cache/grt_tokens/occ2d_small/clean" / self.trace / "tokens.npy", mmap_mode="r"))
            else:
                d = DATA / "cache/grt_tokens/occ2d_small/scale" / rv / self.trace
                rows = np.load(d / "rows.npy")
                lut = np.full(len(self.gt), -1, np.int64)
                lut[rows] = np.arange(len(rows))
                self.tok[rv] = (lut, np.load(d / "tokens.npy", mmap_mode="r"))
        lut, a = self.tok[rv]
        k = row if lut is None else int(lut[row])
        assert k >= 0, (self.trace, rv, row)
        return np.asarray(a[k])

    def camera(self, cv: str | None, row: int) -> np.ndarray:
        if cv is None:
            return NO_CAM
        if cv not in self.cam:
            d = DATA / "cache/camera_bev" / cv / self.trace
            valid = np.load(d / "valid.npy") if (d / "valid.npy").exists() else None
            self.cam[cv] = (np.load(d / "occ.npy", mmap_mode="r"), np.load(d / "entropy.npy", mmap_mode="r"),
                            np.load(d / "quality.npy", mmap_mode="r"), valid)
        occ, ent, qual, valid = self.cam[cv]
        if valid is not None and not valid[row]:
            return NO_CAM
        bits = np.unpackbits(np.asarray(occ[row]), axis=-1, count=N_RNG).astype(np.float32)
        bits[~FOVM] = 0.0
        return np.concatenate([patches(bits), cam_cols(np.asarray(ent[row]), np.asarray(qual[row])), np.ones((1024, 1), np.float32)], 1)

    def target(self, row: int) -> np.ndarray:
        return np.unpackbits(np.asarray(self.gt[row]), axis=-1, count=N_RNG).astype(np.float32)


class Items(Dataset):
    def __init__(self, srcs: dict[str, Src], items: list[tuple[str, int, str]], drop_p: float) -> None:
        self.srcs, self.items, self.drop_p = srcs, items, drop_p

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int):
        t, row, scen = self.items[k]
        s = self.srcs[t]
        drop = self.drop_p > 0 and np.random.default_rng().random() < self.drop_p
        q = s.tokens(radar_variant(scen), row)
        c = NO_CAM if drop else s.camera("tc_" + scen, row)
        return torch.from_numpy(q), torch.from_numpy(c), torch.from_numpy(s.target(row))


def fold_items(fold: str):
    """Train and validation frames of a development fold (protocol v3.1: no frame of a final-fold trace; the row lists stay as they are)."""
    test = refuse_final(FOLDS["locations"][fold])
    train, val = [], []
    for t in grt_train() + HELD:
        if t in test or t in FINAL_TRACES:
            continue
        a = np.load(DATA / "cache/t2_scale/assign" / f"{t}.npz")
        for r, s, sp in zip(a["rows"], a["scen"], a["split"]):
            (train if sp == "train" else val).append((t, int(r), str(s)))
    return train, val, test


MIX = {"clean": 0.25, **{f"{c}_s{l}": 0.075 for c in ("night", "rain", "snow", "smoke", "mud") for l in (2, 3)}}


def scenario_sampler(items: list[tuple[str, int, str]], n: int, seed: int) -> torch.utils.data.WeightedRandomSampler:
    """Protocol v1 (10/17): draw n of the assigned frames with replacement so that the scenarios follow MIX
    (clean 25 %, each weather x S2 / S3 7.5 %), shared by g1r (fusion/g1_protocol.py) and T2's re-run."""
    scen = np.array([s for _, _, s in items])
    w = np.zeros(len(items))
    for s, f in MIX.items():
        m = scen == s
        assert m.any(), f"no frame of {s}"
        w[m] = f / m.sum()
    assert np.isclose(w.sum(), 1.0), set(scen) - set(MIX)
    return torch.utils.data.WeightedRandomSampler(w, n, replacement=True, generator=torch.Generator().manual_seed(seed))


def test_live(model, srcs, test, name, thr, device, workers):
    metric = PolarChamfer2D(mode="chamfer")
    res = {}
    for rv in TEST_RADAR:
        cams = ({"clean": "tc_clean", **{f"night_s{l}": f"tc_night_s{l}" for l in (1, 2, 3, 4)}, "cam_absent": None}
                if rv == "clean" else {rv: "tc_" + rv})
        cfg, grt, grabbed = load_grt(rv, device, 32, workers)
        for t in test:
            s = srcs.setdefault(t, Src(t))
            n = len(s.gt)
            loader, n2 = rows_loader(cfg, t, np.arange(n))
            assert n2 == n, (t, n, n2)
            out = {row: [] for row in cams}
            i = 0
            with torch.no_grad():
                for batch in loader:
                    batch = optree.tree_map(lambda x: x.to(device), batch)
                    grt(grt.transform(batch))
                    q = grabbed["dec"].float()
                    b = q.shape[0]
                    g = torch.from_numpy(np.stack([s.target(r) for r in range(i, i + b)])).to(device)
                    for row, cv in cams.items():
                        c = torch.from_numpy(np.stack([s.camera(cv, r) for r in range(i, i + b)])).to(device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg = model(q, c).float()
                        out[row].append(chamfer_m(lg, g, thr, metric))
                    i += b
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
            for row, v in out.items():
                v = np.concatenate(v)
                d = DATA / "results/chamfer" / f"{name}_{row}_CR" / t
                d.mkdir(parents=True, exist_ok=True)
                np.savez(d / "metrics.npz", chamfer_m=v, ts=ts)
                res.setdefault(row, {})[t] = float(v.mean())
                print(f"TEST {t} {row:10s} mean {v.mean():.3f}", flush=True)
        del grt
        torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--drop-p", type=float, default=0.35)
    ap.add_argument("--val-frames", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thr-rule", choices=["val_min", "anchor"], default="val_min",
                    help="anchor = R1 of eval/t2_threshold_diag.py (pre-registered 10/16): camera-absent cell count matches GRT radar on validation")
    args = ap.parse_args()
    out = DATA / "results/fusion" / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device
    train, val, test = fold_items(args.fold)
    rng = np.random.default_rng(0)
    val = [val[k] for k in rng.permutation(len(val))[:args.val_frames]]
    srcs = {t: Src(t) for t in {x[0] for x in train + val}}
    print(f"fold {args.fold}: train {len(train)} frames, val {len(val)}, test {test}", flush=True)
    model = TokenAdapter(load_unpatch(dev)).to(dev)

    if (out / "adapter.pt").exists():
        model.load_state_dict(torch.load(out / "adapter.pt", map_location=dev), strict=False)
        print("adapter.pt found: skipping training", flush=True)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
        loader = DataLoader(Items(srcs, train, args.drop_p), batch_size=args.batch, shuffle=True, drop_last=True,
                            num_workers=args.workers, persistent_workers=True)
        bce = nn.BCEWithLogitsLoss()
        step, t0, log = 0, time.perf_counter(), open(out / "log.jsonl", "w")
        while step < args.steps:
            for q, c, g in loader:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(q.to(dev).float(), c.to(dev))
                loss = bce(lg.float(), g.to(dev))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                if step % 500 == 0:
                    rec = {"step": step, "loss": float(loss), "it_s": round(step / (time.perf_counter() - t0), 2)}
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    print(rec, flush=True)
                if step >= args.steps:
                    break
        torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("unpatch.")}, out / "adapter.pt")
    model.eval()

    thr_f = out / "threshold_val.json"
    if thr_f.exists():
        thr = json.load(open(thr_f))["chosen"]
    elif args.thr_rule == "anchor":
        from eval import t2_threshold_diag as diag
        diag.DEV = dev
        thr = diag.anchor_threshold(model, srcs, val)
        json.dump({"chosen": thr, "rule": "anchor (R1)"}, open(thr_f, "w"), indent=1)
    else:
        metric = PolarChamfer2D(mode="chamfer")
        thrs = np.arange(-6.0, 2.01, 0.5)
        vals = []
        with torch.no_grad():
            for drop in (0.0, 1.0):  # with the frame's camera, and camera absent
                for q, c, g in DataLoader(Items(srcs, val, drop), batch_size=16, num_workers=args.workers):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(q.to(dev).float(), c.to(dev)).float()
                    g = g.to(dev)
                    vals.append(np.stack([chamfer_m(lg, g, th, metric) for th in thrs], 1))
        vm = np.concatenate(vals).mean(0)
        thr = float(thrs[int(np.argmin(vm))])
        json.dump({"thresholds": thrs.tolist(), "val_mean_m": vm.tolist(), "chosen": thr}, open(thr_f, "w"), indent=1)
    print(f"threshold {thr}", flush=True)
    res = test_live(model, srcs, test, args.name, thr, dev, args.workers)
    json.dump({"fold": args.fold, "threshold": thr, "train_frames": len(train), "test": res}, open(out / "test_summary.json", "w"), indent=2)
    print("DONE", args.name, flush=True)


if __name__ == "__main__":
    main()
