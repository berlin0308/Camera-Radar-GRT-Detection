"""T2 + LiDAR feasibility pilot (10/16; pre-registered in docs/experiments.md the same day).

The fold-fifth T2 adapter (results/fusion/t2s_fifth/adapter.pt) gets a LiDAR branch on the same sum as the camera:
    l_k = MLP_L(LiDAR return bits of patch k [256], ray-cast observability of its 4 x 4 coarse cells [16], present [1])
    z   = block(norm(q + c + l)),  out = q + W0 z,  logit = GRT's frozen unpatch(out)
MLP_L's last layer starts at zero. Fine-tuned on fold fifth's 6 held-out training traces (the scale-up's per-frame
scenarios; LiDAR variant g_<scenario>), LiDAR absent p = 0.3, camera absent p = 0.35. Variant L1 adds a homogeneous-fog
backscatter ring (--clutter): false returns at r0 + N(0, sigma) in a fraction of the columns, real returns behind
removed with p = 0.5. Threshold: R1 anchor. Test: fifth, every 2nd GT row, the claim-2 rows (no smoke plume).

  python fusion/token_adapter_lidar.py --name t2l0_fifth
  python fusion/token_adapter_lidar.py --name t2l1_fifth --clutter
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
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from bev.grt_tokens_rows import load_grt, rows_loader  # noqa: E402
from eval.polar_chamfer import PolarChamfer2D  # noqa: E402
from fusion.dev_split import FINAL_TRACES  # noqa: E402
from fusion.token_adapter import FOVM, N_RNG, P, RES, TokenAdapter, load_unpatch, patches  # noqa: E402
from fusion.token_adapter_scale import NO_CAM, Src  # noqa: E402
from iq1m_paths import DATA  # noqa: E402
from scripts.t2_scale_assign import HELD, radar_variant  # noqa: E402

TEST = "outdoor/fifth"
PREFIX = "g_"  # LiDAR cache prefix: g_ = filter v2 (validation stage), u_ = formal (no filter, 0.6 m cut)
TRAIN = [t for t in HELD if t != TEST and t not in FINAL_TRACES]   # protocol v3.1
NL = P * P + 16 + 1
NO_LID = np.zeros((1024, NL), np.float32)
GRID = np.arange(-7.0, -1.99, 0.5)
# row -> (radar variant, camera variant, LiDAR variant or None, T2 C+R reference row)
ROWS = {"clean_CLR": ("clean", "tc_clean", "g_clean", "clean"), "clean_noL": ("clean", "tc_clean", None, "clean"),
        "lsector_s2": ("clean", "tc_clean", "g_mud_s2", "clean"), "lsector_s3": ("clean", "tc_clean", "g_mud_s3", "clean"),
        "lsector_s4": ("clean", "tc_clean", "g_mud_s4", "clean"), "lidar_dropout": ("clean", "tc_clean", None, "clean"),
        "night4_lsector3": ("clean", "tc_night_s4", "g_mud_s3", "night_s4"),
        **{f"smoke_s{l}": (f"smoke_s{l}", f"tc_smoke_s{l}", f"g_smoke_s{l}", f"smoke_s{l}") for l in (2, 3, 4)},
        **{f"hsmoke_s{l}": (f"smoke_s{l}", f"tc_smoke_s{l}", f"g_hsmoke_s{l}", f"smoke_s{l}") for l in (2, 3, 4)},
        "mud_s3": ("mud_s3", "tc_mud_s3", "g_mud_s3", "mud_s3"), "rain_s3": ("rain_s3", "tc_rain_s3", "g_rain_s3", "rain_s3")}


class LSrc(Src):
    """Src + LiDAR features (and the clutter augmentation)."""

    def lidar(self, v: str | None, row: int, rng=None, clutter: bool = False, sector: bool = False) -> np.ndarray:
        if v is None:
            return NO_LID
        key = "L:" + v
        if key not in self.cam:
            d = DATA / "cache/lidar_bev" / v / self.trace
            self.cam[key] = (np.load(d / "occ.npy", mmap_mode="r"), np.load(d / "obs.npy", mmap_mode="r"))
        occ, obs = self.cam[key]
        bits = np.unpackbits(np.asarray(occ[row]), axis=-1, count=N_RNG).astype(bool)
        ob = np.asarray(obs[row]).astype(np.float32) / 255.0                       # [256 coarse az, 64 coarse range]
        if clutter and rng is not None and rng.random() < 0.3:
            bits, ob = fog_ring(bits.copy(), ob.copy(), rng)
        if sector and rng is not None and rng.random() < 0.3:  # L2: LiDAR-only blocked sector (our mud model, S2 / S3 widths)
            w = float(rng.choice([60.0, 120.0]))
            c0 = rng.uniform(-56.0, 56.0)
            m = np.abs(np.linspace(-90.0, 90.0, 1024) - c0) <= w / 2
            bits = bits.copy(); ob = ob.copy()
            bits[m] = False
            ob[np.flatnonzero(m.reshape(256, 4).any(1))] = 0.0
        bits = bits.astype(np.float32)
        bits[~FOVM] = 0.0
        o = ob.reshape(64, 4, 16, 4).transpose(0, 2, 1, 3).reshape(1024, 16)      # token k = az patch k // 16, range k % 16
        return np.concatenate([patches(bits), o, np.ones((1024, 1), np.float32)], 1)


RING_MIN = 1.5  # L1 / L2 (filter v2 inputs); L2u (u_ inputs, 0.6 m cut): 0.6, set by --ring-min


def fog_ring(bits: np.ndarray, ob: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Homogeneous-fog backscatter: false returns at a common range r0 + N(0, sigma) in a fraction of the columns."""
    r0, sig, rho = rng.uniform(RING_MIN, 10.0), rng.uniform(0.2, 1.5), rng.uniform(0.1, 0.8)
    cols = np.flatnonzero(rng.random(1024) < rho)
    rb = np.clip(((r0 + rng.normal(0, sig, len(cols))) / RES).astype(int), 1, N_RNG - 1)
    occl = rng.random(len(cols)) < 0.5
    for c, b, o in zip(cols, rb, occl):
        if o:
            bits[c, b + 1:] = False
            ob[c // 4, b // 4 + 1:] = 0.0
        bits[c, b] = True
    return bits, ob


class TokenAdapterL(TokenAdapter):
    def __init__(self, unpatch: nn.Module, d: int = 512) -> None:
        super().__init__(unpatch, d)
        self.lid = nn.Sequential(nn.Linear(NL, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.lid[2].weight)
        nn.init.zeros_(self.lid[2].bias)

    def forward(self, q, c, l):
        z = self.block(self.norm(q + self.cam(c) + self.lid(l)))
        return self.unpatch(q + self.out(z))[:, 0, 0, :, :, 0]


class Items(Dataset):
    def __init__(self, srcs, items, cam_p, lid_p, clutter, sector=False):
        self.srcs, self.items, self.cam_p, self.lid_p, self.clutter, self.sector = srcs, items, cam_p, lid_p, clutter, sector

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        t, row, scen = self.items[k]
        s, rng = self.srcs[t], np.random.default_rng()
        lv = PREFIX + ("clean" if scen == "clean" or scen.startswith("night") else scen)
        q = s.tokens(radar_variant(scen), row)
        c = NO_CAM if rng.random() < self.cam_p else s.camera("tc_" + scen, row)
        l = NO_LID if rng.random() < self.lid_p else s.lidar(lv, row, rng, self.clutter, self.sector)
        return torch.from_numpy(q), torch.from_numpy(c), torch.from_numpy(l), torch.from_numpy(s.target(row))


def items_of(split: str):
    out = []
    for t in TRAIN:
        a = np.load(DATA / "cache/t2_scale/assign" / f"{t}.npz")
        out += [(t, int(r), str(s)) for r, s, sp in zip(a["rows"], a["scen"], a["split"]) if sp == split]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--clutter", action="store_true")
    ap.add_argument("--sector", action="store_true", help="L2: independent LiDAR-only sector blockage augmentation")
    ap.add_argument("--prefix", default="g_", help="LiDAR cache prefix (u_ = formal benchmark inputs)")
    ap.add_argument("--ring-min", type=float, default=1.5, help="fog-ring base range lower bound (m)")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--every", type=int, default=2)
    args = ap.parse_args()
    global PREFIX, RING_MIN
    PREFIX, RING_MIN = args.prefix, args.ring_min
    for k, (rv, cv, lv, ref) in list(ROWS.items()):
        if lv is not None:
            ROWS[k] = (rv, cv, PREFIX + lv[2:], ref)
    dev = "cuda:0"
    torch.manual_seed(0)
    out = DATA / "results/fusion" / args.name
    out.mkdir(parents=True, exist_ok=True)
    srcs = {t: LSrc(t) for t in TRAIN + [TEST]}
    train, val = items_of("train"), items_of("val")
    val = [val[k] for k in np.random.default_rng(0).permutation(len(val))[:1500]]
    model = TokenAdapterL(load_unpatch(dev)).to(dev)
    model.load_state_dict(torch.load(DATA / "results/fusion/t2s_fifth/adapter.pt", map_location=dev), strict=False)
    print(f"{args.name}: train {len(train)}, val {len(val)}, clutter {args.clutter}", flush=True)
    if (out / "adapter.pt").exists():
        model.load_state_dict(torch.load(out / "adapter.pt", map_location=dev), strict=False)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=args.steps, pct_start=0.05)
        loader = DataLoader(Items(srcs, train, 0.35, 0.3, args.clutter, args.sector), batch_size=16, shuffle=True, drop_last=True,
                            num_workers=10, persistent_workers=True)
        bce, step = nn.BCEWithLogitsLoss(), 0
        while step < args.steps:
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
                if step >= args.steps:
                    break
        torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("unpatch.")}, out / "adapter.pt")
    model.eval()
    fov = torch.from_numpy(FOVM).to(dev)[None, :, None]

    # R1 anchor: camera and LiDAR absent, FOV cell count = GRT radar (uint8 >= 3) on the validation rows
    cnt, target = np.zeros(len(GRID)), 0
    with torch.no_grad():
        for q, c, l, _ in DataLoader(Items(srcs, [(t, r, "clean") for t, r, _ in val], 1.0, 1.0, False), batch_size=16, num_workers=8):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(q.to(dev).float(), c.to(dev), l.to(dev)).float().masked_fill(~fov, -1e9)
            cnt += np.array([(lg > th).sum().item() for th in GRID])
    for t in sorted({v[0] for v in val}):
        p = np.load(DATA / "cache/radar_bev/clean" / t / "prob.npy", mmap_mode="r")
        target += sum(int((np.asarray(p[r])[FOVM] >= 3).sum()) for tt, r, _ in val if tt == t)
    thr = float(GRID[int(np.argmin(np.abs(cnt - target)))])
    print(f"threshold (R1 anchor) {thr}", flush=True)

    metric = PolarChamfer2D(mode="chamfer")
    s = srcs[TEST]
    rows = np.arange(0, len(s.gt), args.every)
    ts = np.load(DATA / "cache/lidar_bev/clean" / TEST / "ts.npy")[rows]
    res = {}
    for rv in sorted({v[0] for v in ROWS.values()}):
        group = {k: v for k, v in ROWS.items() if v[0] == rv}
        cfg, grt, grabbed = load_grt(rv, dev, 32, 8)
        loader, _ = rows_loader(cfg, TEST, rows)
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
        for k, v in acc.items():
            v = np.concatenate(v)
            d = DATA / "results/chamfer" / f"{args.name}_{k}" / TEST
            d.mkdir(parents=True, exist_ok=True)
            np.savez(d / "metrics.npz", chamfer_m=v, ts=ts)
            res[k] = float(v.mean())
            print(f"TEST {k:16s} {v.mean():.3f}", flush=True)
        del grt
        torch.cuda.empty_cache()

    # summary on the same frames: T2 C+R of the matching row, g1 C+L+R
    C = DATA / "results/chamfer"

    def on_rows(name):
        f = C / name / TEST / "metrics.npz"
        if not f.exists():
            return None
        m = np.load(f)
        j = np.searchsorted(m["ts"], ts)
        return float(m["chamfer_m"][j].mean())
    lines = [f"# {args.name}: T2 + LiDAR pilot on fifth (every {args.every}th row, threshold {thr}, clutter aug {args.clutter}, sector aug {args.sector}, LiDAR {PREFIX}*, ring min {RING_MIN} m)\n",
             "| row | T2+L (C+L+R) | T2 C+R | Δ vs T2 C+R | g1 C+L+R |", "|---|---|---|---|---|"]
    for k, (_, _, _, ref) in ROWS.items():
        a, b = res[k], on_rows(f"t2s_fifth_{ref}_CR")
        g1 = on_rows(f"fusion_pp_g1_hahner_{k}_CLR" if k.startswith("hsmoke") else f"fusion_avail_resid_g1_{k}_CLR")
        lines.append(f"| {k} | **{a:.3f}** | {b:.3f} | {a - b:+.3f} | {'—' if g1 is None else f'{g1:.3f}'} |")
    (DATA / "results/sweep" / f"{args.name}_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    json.dump({"threshold": thr, "test": res, "clutter": args.clutter}, open(out / "test_summary.json", "w"), indent=2)


if __name__ == "__main__":
    b = np.zeros((1024, 256), bool); b[5, 100] = True
    ob = np.ones((256, 64), np.float32)
    nb, _ = fog_ring(b.copy(), ob.copy(), np.random.default_rng(1))
    assert nb.sum() > 0
    main()
