"""T2 + LiDAR scale-up (10/16, Po-Lin; pre-registered in docs/experiments.md the same day).

L2u's recipe (fusion/token_adapter_lidar.py: LiDAR branch, fog-ring + sector augmentation, ring min 0.6 m, u_* inputs,
8000 fine-tuning steps, LiDAR absent p = 0.3, camera absent p = 0.35, R1 anchor threshold) on each fold's full T2
training data (fusion/token_adapter_scale.fold_items: GRT's 35 training traces + the held-out traces outside the fold),
starting from that fold's T2 adapter of the same seed (t2s_<fold> seed 0, t2s2_<fold> seed 1). Test: every GT row of
the fold's test traces, the claim-2 rows of the pilot; per-frame Chamfer to results/chamfer/<name>_<row>/<trace>.
--summary writes results/sweep/t2lu_scale_summary.md over every finished run (vs T2 C+R of the same seed, and vs g1 retrained on
the same u_ inputs, pp_g1r_*).

  python fusion/token_adapter_lidar_scale.py --fold fifth --seed 0
  python fusion/token_adapter_lidar_scale.py --summary
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bev"))

import numpy as np  # noqa: E402
import optree  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import fusion.token_adapter_lidar as TL  # noqa: E402
from bev.grt_tokens_rows import load_grt, rows_loader  # noqa: E402
from eval.polar_chamfer import PolarChamfer2D  # noqa: E402
from fusion.token_adapter import FOVM, RES, load_unpatch  # noqa: E402
from fusion.token_adapter_scale import FOLDS, fold_items  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

TL.PREFIX, TL.RING_MIN = "u_", 0.6
ROWS = {k: (rv, cv, None if lv is None else "u_" + lv[2:], ref) for k, (rv, cv, lv, ref) in TL.ROWS.items()}
SHORT = {"fifth": "fifth", "ptbreeze": "ptbreeze", "shadyside.central": "central"}
G1U = {"fifth": "pp_g1u_fifth", "ptbreeze": "pp_g1u_ptb", "shadyside.central": "pp_g1u_cen"}  # g1 eval-only on u_: preprocessing mismatch
OWN = ["lsector_s2", "lsector_s3", "lsector_s4", "lidar_dropout", "night4_lsector3", "smoke_s2", "smoke_s3", "smoke_s4", "mud_s3", "rain_s3"]
C = DATA / "results/chamfer"


def names(fold: str, seed: int) -> tuple[str, str]:
    """(this run, the T2 adapter it starts from)."""
    s = SHORT[fold]
    if seed == 0:  # central's seed-0 T2 result of record is the R1 re-test (same weights, R1 threshold)
        return f"t2lu_{s}", "t2s_central_r1" if s == "central" else f"t2s_{s}"
    return f"t2lu{seed + 1}_{s}", f"t2s{seed + 1}_{s}"


def run(fold: str, seed: int, steps: int, dev: str) -> None:
    name, t2 = names(fold, seed)
    out = DATA / "results/fusion" / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    train, val, test = fold_items(fold)
    val = [val[k] for k in np.random.default_rng(0).permutation(len(val))[:1500]]
    srcs = {t: TL.LSrc(t) for t in {x[0] for x in train + val} | set(test)}
    model = TL.TokenAdapterL(load_unpatch(dev)).to(dev)
    model.load_state_dict(torch.load(DATA / "results/fusion" / t2 / "adapter.pt", map_location=dev), strict=False)
    print(f"{name}: from {t2}, train {len(train)}, val {len(val)}, test {test}", flush=True)
    if (out / "adapter.pt").exists():
        model.load_state_dict(torch.load(out / "adapter.pt", map_location=dev), strict=False)
        print("adapter.pt found: skipping training", flush=True)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=steps, pct_start=0.05)
        loader = DataLoader(TL.Items(srcs, train, 0.35, 0.3, True, True), batch_size=16, shuffle=True, drop_last=True,
                            num_workers=10, persistent_workers=True)
        bce, step = nn.BCEWithLogitsLoss(), 0
        while step < steps:
            for q, c, l, g in loader:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(q.to(dev).float(), c.to(dev), l.to(dev))
                loss = bce(lg.float(), g.to(dev))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                if step % 500 == 0:
                    print({"step": step, "loss": round(float(loss), 4)}, flush=True)
                if step >= steps:
                    break
        torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("unpatch.")}, out / "adapter.pt")
    model.eval()
    fov = torch.from_numpy(FOVM).to(dev)[None, :, None]

    thr_f = out / "threshold_val.json"
    if thr_f.exists():
        thr = json.load(open(thr_f))["chosen"]
    else:  # R1 anchor: camera and LiDAR absent, FOV cell count = GRT radar (uint8 >= 3) on the validation rows
        cnt, target = np.zeros(len(TL.GRID)), 0
        with torch.no_grad():
            for q, c, l, _ in DataLoader(TL.Items(srcs, [(t, r, "clean") for t, r, _ in val], 1.0, 1.0, False),
                                         batch_size=16, num_workers=8):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(q.to(dev).float(), c.to(dev), l.to(dev)).float().masked_fill(~fov, -1e9)
                cnt += np.array([(lg > th).sum().item() for th in TL.GRID])
        for t in sorted({v[0] for v in val}):
            p = np.load(DATA / "cache/radar_bev/clean" / t / "prob.npy", mmap_mode="r")
            target += sum(int((np.asarray(p[r])[FOVM] >= 3).sum()) for tt, r, _ in val if tt == t)
        thr = float(TL.GRID[int(np.argmin(np.abs(cnt - target)))])
        json.dump({"chosen": thr, "rule": "anchor (R1), camera and LiDAR absent"}, open(thr_f, "w"), indent=1)
    print(f"threshold (R1 anchor) {thr}", flush=True)

    metric = PolarChamfer2D(mode="chamfer")
    for rv in sorted({v[0] for v in ROWS.values()}):
        group = {k: v for k, v in ROWS.items() if v[0] == rv}
        if all((C / f"{name}_{k}" / t / "metrics.npz").exists() for k in group for t in test):
            continue
        cfg, grt, grabbed = load_grt(rv, dev, 32, 8)
        for t in test:
            s = srcs[t]
            rows = np.arange(len(s.gt))
            loader, n2 = rows_loader(cfg, t, rows)
            assert n2 == len(rows), (t, n2)
            acc, i = {k: [] for k in group}, 0
            with torch.no_grad():
                for batch in loader:
                    batch = optree.tree_map(lambda x: x.to(dev), batch)
                    grt(grt.transform(batch))
                    q = grabbed["dec"].float()
                    rr = rows[i:i + q.shape[0]]
                    g = torch.from_numpy(np.stack([s.target(r) for r in rr])).to(dev).bool() & fov
                    for k, (_, cv, lv, _) in group.items():
                        c = torch.from_numpy(np.stack([s.camera(cv, r) for r in rr])).to(dev)
                        l = torch.from_numpy(np.stack([s.lidar(lv, r) for r in rr])).to(dev)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg = model(q, c, l).float()
                        acc[k].append(metric((lg > thr) & fov, g).cpu().numpy() * RES)
                    i += len(rr)
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
            for k, v in acc.items():
                v = np.concatenate(v)
                d = C / f"{name}_{k}" / t
                d.mkdir(parents=True, exist_ok=True)
                np.savez(d / "metrics.npz", chamfer_m=v, ts=ts)
                print(f"TEST {t} {k:16s} {v.mean():.3f}", flush=True)
        del grt
        torch.cuda.empty_cache()
    json.dump({"fold": fold, "seed": seed, "from": t2, "threshold": thr, "train_frames": len(train)},
              open(out / "test_summary.json", "w"), indent=2)
    print("DONE", name, flush=True)


def mean(name: str, traces: list[str]):
    v = [np.load(C / name / t / "metrics.npz")["chamfer_m"] for t in traces if (C / name / t / "metrics.npz").exists()]
    return float(np.concatenate(v).mean()) if len(v) == len(traces) else None


def summary() -> None:
    f = lambda x: "—" if x is None else f"{x:.3f}"
    out = ["# T2 + LiDAR scale-up (L2u recipe, every fold, seeds 0 / 1)\n",
           "Mean Chamfer (m), frames pooled over the fold's test traces. **A** = T2+L (C+L+R; `clean_noL` / `lidar_dropout` "
           "without LiDAR), T2 = T2 C+R of the same seed on the matching row, g1r = g1 under protocol v1 (same seed; fusion/g1_protocol.py); g1u = g1's filter-v2 checkpoint on u_ inputs (preprocessing mismatch, reference only) "
           "(C+L+R; `clean_noL` = its C+R). Bars per fold and seed (pre-registered): Hahner S3 A − T2 ≤ +0.10; "
           "own-simulator rows within +0.01 of T2 on ≥ 8 / 10; clean without LiDAR within +0.01 of T2.\n"]
    for fold in FOLDS["locations"]:
        if fold not in SHORT:
            continue
        test = FOLDS["locations"][fold]
        for seed in (0, 1):
            name, t2 = names(fold, seed)
            if not (DATA / "results/fusion" / name / "test_summary.json").exists():
                out.append(f"## {fold}, seed {seed}: not finished\n")
                continue
            thr = json.load(open(DATA / "results/fusion" / name / "test_summary.json"))["threshold"]
            out += [f"## {fold}, seed {seed} (threshold {thr})\n", "| row | A | T2 C+R | A − T2 | g1r | A − g1r | g1u (preprocessing mismatch) |", "|---|---|---|---|---|---|---|"]
            d, a_all, g_all = {}, [], []
            for k, (_, _, _, ref) in ROWS.items():
                a, b = mean(f"{name}_{k}", test), mean(f"{t2}_{ref}_CR", test)
                sfx = {"clean_CLR": "clean_CLR", "clean_noL": "clean_CR"}.get(k, f"{k}_CLR")
                g = mean(f"fusion_g1r_{SHORT[fold]}_s{seed}_{sfx}", test)
                gu = mean(f"fusion_{G1U[fold]}_{sfx}", test)
                d[k] = None if a is None or b is None else a - b
                if a is not None and g is not None:
                    a_all.append(a); g_all.append(g)
                out.append(f"| {k} | **{f(a)}** | {f(b)} | {'—' if d[k] is None else f'{d[k]:+.3f}'} | {f(g)} | "
                           f"{'—' if a is None or g is None else f'{a - g:+.3f}'} | {f(gu)} |")
            own = sum(d[k] is not None and d[k] <= 0.01 for k in OWN)
            ok = [d["hsmoke_s3"] is not None and d["hsmoke_s3"] <= 0.10, own >= 8, d["clean_noL"] is not None and d["clean_noL"] <= 0.01]
            out.append(f"\nBars: Hahner S3 {'pass' if ok[0] else '**fail**'}; own-simulator {own} / 10 {'pass' if ok[1] else '**fail**'}; "
                       f"LiDAR absent {'pass' if ok[2] else '**fail**'}. Mean over the {len(a_all)} rows with g1r: A {np.mean(a_all) if a_all else float('nan'):.3f} "
                       f"vs g1r {np.mean(g_all) if g_all else float('nan'):.3f}\n")
    p = DATA / "results/sweep/t2lu_scale_summary.md"
    p.write_text("\n".join(out) + "\n")
    print("\n".join(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", choices=list(SHORT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.fold:
        run(args.fold, args.seed, args.steps, args.device)
    summary()


if __name__ == "__main__":
    assert names("shadyside.central", 1) == ("t2lu2_central", "t2s2_central") and names("fifth", 0) == ("t2lu_fifth", "t2s_fifth") and names("shadyside.central", 0)[1] == "t2s_central_r1"
    assert all(lv is None or lv.startswith("u_") for _, _, lv, _ in ROWS.values())
    main()
