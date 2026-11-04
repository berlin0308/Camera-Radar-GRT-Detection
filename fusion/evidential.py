"""D* (2026-10-12): per-cell evidential fusion of the sensors' BEV maps, no training.

Literature check `docs/research-fusion-mechanisms-2026-10-12.md`: the per-cell version of selector D with a principled
combination rule (Dempster's rule with Shafer discounting; Richter et al., FUSION 2022, add the ER rule's
conflict-modulated credibility, `er: true`). Every sensor contributes, per cell, a mass on {occupied, free, unknown}:

  radar   o = u_R s,          f = u_R (1 - s),                  s = sigmoid(logit p_R - logit tau_R)   (GRT at its own
                                                                 validation operating point; radar alone = R_t exactly);
                                                                 f capped by c_radar: a radar miss is weak evidence of
                                                                 free space (a radome-blocked radar otherwise empties
                                                                 the map dogmatically, grid v1: mud S3 4-6 m)
  LiDAR   o = u_L occ,        f = u_L (1 - occ) [observed: 1, shadowed: c_shadow]  (ray-cast observability `obs`; the GT
                                                                 is single-frame LiDAR occupancy, so a shadowed cell is
                                                                 free *for the metric* — c_shadow sets how far to follow it)
  camera  o = u_C occ_C,      f = u_C c_C (1 - occ_C)            (the camera's "free" is weaker evidence: c_C <= 1)
  unknown = 1 - o - f;  u_m = present_m x credibility b_m x measured availability (inputs `physics_p10`: u_L = x[17],
  u_C = x[18], eval/availability.py), so a dropped, blocked, clutter-filled or dark sensor contributes *no evidence*
  instead of a correction at the wrong scale (the Stage 1 failure).
Output logit = logit(o / (o + f)) of the combined mass: 0 = occupied belief equals free belief; the decision threshold is
chosen on validation like every other head (fusion/pick_threshold.py). Parameters: b_L, b_C, c_C (b_R = 1, the anchor),
chosen on the validation frames of the training traces by a 3 x 3 x 3 grid at logit 0 (`--pick`). No gradient anywhere.

  python fusion/evidential.py --pick --device cuda:0            # grid search -> prints the best (b_L, b_C, c_C)
  python fusion/evidential.py --init --run pp_dstar --config configs/fusion/pp_dstar.yaml   # writes best.pt + trained.ok
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.availability import OBS10  # noqa: E402
from fusion.dev_split import dev_train_traces  # noqa: E402
from iq1m_paths import CACHE, DATA  # noqa: E402

EPS = 1e-6
# Blocked-radar switch (10/12, grids v1-v3): a radome-blocked radar (mud S3 / S4) reports a probability map whose maximum
# inside the FOV is 0.02-0.04 on every frame, while every weather variant keeps a maximum >= 0.075 at its 5th percentile
# (clean 0.66, rain S3 0.18, rain S4 0.075, snow S4 0.30, smoke S4 0.64; fifth, prob caches). Below P_ALIVE the radar's
# evidence is dropped (unknown), otherwise its free mass is trusted in full (grid v3: capping it costs every other row).
# The earlier switch on the coverage proxy x[14] (fraction of cells above 0.5) fired on weather frames too (grid v2).
P_ALIVE = 0.06


def dempster(masses: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine (o_i, f_i) masses (unknown = 1 - o - f) over {occ, free}; -> (o, f, conflict K of the last step)."""
    o, f = masses[0]
    k_tot = torch.zeros_like(o)
    for o2, f2 in masses[1:]:
        u1, u2 = 1 - o - f, 1 - o2 - f2
        conflict = o * f2 + f * o2
        norm = (1 - conflict).clamp_min(EPS)
        o, f = (o * o2 + o * u2 + u1 * o2) / norm, (f * f2 + f * u2 + u1 * f2) / norm
        k_tot = 1 - (1 - k_tot) * (1 - conflict)
    return o, f, k_tot


class EvidentialFusion(nn.Module):
    def __init__(self, in_channels: int = 19, radar_tau: float = 0.0137, b_lidar: float = 1.0, b_camera: float = 1.0,
                 c_camera: float = 0.5, c_shadow: float = 0.0, c_radar: float = 1.0, er: bool = False,
                 occ_floor: float = 0.0, layout: str = "physics_p10", use_cell: bool = False, alive_switch: bool = True) -> None:
        super().__init__()
        assert in_channels == 19 and layout in ("physics_p10", "physics_v2", "physics_v3"), "D* needs a physics_* layout"
        self.v2 = layout in ("physics_v2", "physics_v3")
        self.v3 = layout == "physics_v3"            # radar credibility from x[14] (frame) and x[15] (per cell)
        self.use_cell, self.alive_switch = use_cell, alive_switch
        self.register_buffer("occ_floor", torch.tensor(occ_floor))
        self.radar_offset = float(torch.logit(torch.tensor(radar_tau)))
        self.register_buffer("b", torch.tensor([1.0, b_lidar, b_camera]))
        self.register_buffer("c_camera", torch.tensor(c_camera))
        self.register_buffer("c_shadow", torch.tensor(c_shadow))
        self.register_buffer("c_radar", torch.tensor(c_radar))
        self.er = er

    def masses(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        x = x.float()
        present = x[:, 3:6] > 0.5
        fov = x[:, 6] > 0.5
        s = torch.sigmoid(torch.logit(x[:, 0].clamp(1 / 510, 1 - 1 / 510)) - self.radar_offset)
        p_max = torch.where(fov, x[:, 0], torch.zeros_like(x[:, 0])).amax((1, 2), keepdim=True)
        alive = (p_max >= P_ALIVE).float() if self.alive_switch else torch.ones_like(p_max)
        u_r = present[:, 0].float() * self.b[0] * alive                            # radome-blocked radar -> unknown
        if self.v3:                                   # D*-v3: measured radar credibility (ego-speed x cube entropy, per cell)
            u_r = u_r * x[:, 14]
            if self.use_cell:
                u_r = u_r * x[:, 15]
        occ_l, obs = x[:, 1] > 0.5, x[:, 7] > 0
        if self.v2:
            # D*-v2 (10/12): a LiDAR *return* is evidence of occupancy wherever the column is observed (dropout leaves the
            # surviving returns real); the *absence* of a return is evidence of free space only while the LiDAR still
            # reaches far (x[17] = observed-column reach term, frame level; dropout and scattering clutter both drop it).
            # occ_floor = the credibility a return keeps when the reach is gone (0 = v1 behaviour, 1 = always trusted).
            obs_term = (x[:, 7].mean(2, keepdim=True) / OBS10).clamp(0, 1)         # per-column observability, p10 scale
            reach = x[:, 17]
            u_l = present[:, 1].float() * self.b[1] * obs_term * torch.maximum(reach, self.occ_floor)
            u_lf = present[:, 1].float() * self.b[1] * obs_term * reach
        else:
            u_l = u_lf = present[:, 1].float() * self.b[1] * x[:, 17]
        free_l = (~occ_l).float() * torch.where(obs, torch.ones_like(x[:, 7]), self.c_shadow.expand_as(x[:, 7]))
        occ_c = x[:, 2] > 0.5
        u_c = (present[:, 2] & fov).float() * self.b[2] * x[:, 18]
        return [(u_r * s, u_r * self.c_radar * (1 - s)),
                (u_l * occ_l.float(), u_lf * free_l),
                (u_c * occ_c.float(), u_c * self.c_camera * (~occ_c).float())]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self.masses(x)
        if self.er:  # ER rule: discount every source by r_i = 1 - (1 - b_i) K, K = the conflict of the plain combination
            _, _, k = dempster(m)
            m = [((1 - (1 - b) * k) * o, (1 - (1 - b) * k) * f) for b, (o, f) in zip(self.b, m)]
        o, f, _ = dempster(m)
        return torch.logit(((o + EPS) / (o + f + 2 * EPS)).clamp(EPS, 1 - EPS))


GRID = {"b_camera": (0.6, 0.8), "c_camera": (1.0,), "c_shadow": (1.0,), "c_radar": (1.0,)}  # v4: v1-v3 settled the rest
# D*-v2 grid (10/12): the LiDAR asymmetry (occ_floor), the ER conflict discount and the LiDAR credibility; the rest from v4
GRID_V2 = {"b_lidar": (0.8, 1.0), "b_camera": (0.8,), "c_camera": (1.0,), "c_shadow": (1.0,), "c_radar": (1.0,),
           "occ_floor": (0.0, 0.5, 1.0), "er": (False, True)}
# D*-v3 grid (10/13): v2's winner (b_L 1, occ_floor 1, no ER) + the radar credibility: frame term always on, per-cell term
# and the old P_ALIVE switch as options; b_C re-checked
GRID_V3 = {"b_lidar": (1.0,), "b_camera": (0.6, 0.8), "c_camera": (1.0,), "c_shadow": (1.0,), "c_radar": (1.0,),
           "occ_floor": (1.0,), "er": (False,), "use_cell": (False, True), "alive_switch": (False, True)}
PICK_SCENARIOS = ["clean", "night_s3", "smoke_s2", "smoke_s3", "rain_s3", "snow_s3", "mud_s3", "lsector_s3", "lidar_dropout"]


def pick(args) -> None:
    """Grid over (b_L, b_C, c_C) on the validation frames of the training traces (same split as fusion/train.py),
    Chamfer at logit 0 for C+L+R and C+R on PICK_SCENARIOS; the choice = argmin of the mean over the (scenario, mode)
    rows whose best value is below 3 m (dead rows excluded, as in fusion/pick_threshold.py). Writes
    results/sweep/dstar_pick.json."""
    from torch.utils.data import DataLoader
    from eval.polar_chamfer import PolarChamfer2D
    from fusion.dataset import FusionEvalSet, Item, TraceCache, available_scenarios, fov_columns, split_train_val
    from fusion.train import gpu_input, mode_name
    cfg = yaml.safe_load(open(REPO / args.config))
    folds = yaml.safe_load(open(REPO / "configs/fusion/folds_s4.yaml"))
    fov_cfg = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    fov = fov_columns(fov_cfg["az_min"], fov_cfg["az_max"])
    device = torch.device(args.device)
    train_traces = dev_train_traces(folds["locations"], args.fold)   # protocol v3.1: no final-fold trace
    caches = {t: TraceCache(CACHE, t) for t in train_traces}
    layout = cfg.get("inputs", "physics_p10")
    grid = GRID_V3 if layout == "physics_v3" else GRID_V2 if layout == "physics_v2" else GRID
    scenarios = {k: v for k, v in available_scenarios(caches, cfg["scenarios"], layout).items() if k in PICK_SCENARIOS}
    res = {t: json.load(open(DATA / "iq1m" / t / "radar/radar.json"))["range_resolution"] for t in train_traces}
    val_items = []
    for t in train_traces:
        _, va = split_train_val(caches[t], folds["train_stride"], folds["val_fraction"], folds["val_gap_s"])
        val_items += [Item(t, i) for i in va]
    val_items = val_items[::max(1, len(val_items) // args.val_frames)][:args.val_frames]
    res_per_item = torch.tensor([res[it.trace] for it in val_items])
    combos = list(itertools.product(*grid.values()))
    models = [EvidentialFusion(19, cfg["model"].get("radar_tau", 0.0137), layout=layout,
                               **{"er": cfg["model"].get("er", False), **dict(zip(grid, c))}).to(device).eval() for c in combos]
    metric = PolarChamfer2D(mode="chamfer")
    fov_t = torch.from_numpy(fov).to(device)
    rows = {}  # (scenario, mode) -> [mean Chamfer per combo]
    print(f"D* pick: {len(val_items)} validation frames, {len(combos)} combos, scenarios {list(scenarios)}", flush=True)
    for scen, spec in scenarios.items():
        for drop in (frozenset(), frozenset(["lidar"])):
            mode = mode_name(spec, drop)
            if not mode or (scen, mode) in rows:
                continue
            dl = DataLoader(FusionEvalSet(caches, val_items, spec, fov, drop, layout), batch_size=16, num_workers=4)
            bins = [[] for _ in combos]
            with torch.no_grad():
                for x, y, _ in dl:
                    xg = gpu_input(x, device)
                    g = y.to(device) & fov_t[None, :, None]
                    for k, m in enumerate(models):
                        bins[k].append(metric((m(xg) > 0) & fov_t[None, :, None], g).cpu())
            means = [float((torch.cat(b) * res_per_item[:len(torch.cat(b))]).mean()) for b in bins]
            rows[(scen, mode)] = means
            best = int(np.argmin(means))
            print(f"VAL {scen:12s} {mode:4s} best {means[best]:.3f} at {dict(zip(grid, combos[best]))}  "
                  f"(first combo: {means[0]:.3f})", flush=True)
    alive = [v for v in rows.values() if min(v) <= 3.0] or list(rows.values())
    mean = np.mean(alive, axis=0)
    best = int(np.argmin(mean))
    out = {"grid": {k: list(v) for k, v in grid.items()}, "val_frames": len(val_items), "combos": combos,
           "rows": {f"{s}/{m}": v for (s, m), v in rows.items()}, "mean_over_alive_rows": mean.tolist(),
           "chosen": dict(zip(grid, combos[best])), "chosen_mean_m": float(mean[best])}
    path = DATA / "results/sweep" / ("dstar_pick.json" if layout == "physics_p10" else f"dstar_pick_{layout}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"chosen {out['chosen']} mean {mean[best]:.3f} over {len(alive)} rows -> {path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--init", action="store_true", help="write best.pt / trained.ok for --run from --config")
    p.add_argument("--run")
    p.add_argument("--config")
    p.add_argument("--fold", default="fifth")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--pick", action="store_true", help="grid search of (b_L, b_C, c_C) on validation")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--val-frames", type=int, default=400)
    a = p.parse_args()
    if a.pick:
        return pick(a)
    if a.selftest:
        torch.manual_seed(0)
        m = EvidentialFusion()
        x = torch.zeros(1, 19, 8, 8); x[:, 3:6] = 1; x[:, 6] = 1; x[:, 14] = 1; x[:, 17] = 1; x[:, 18] = 0
        x[:, 0] = 0.0137; x[0, 0, 0, 0] = 0.5             # radar at its threshold (alive: one strong cell), LiDAR shadowed, camera dark
        assert torch.allclose(m(x)[0, 1:], torch.zeros(7, 8), atol=1e-3)
        x[:, 18] = 1                                      # camera available and empty: free evidence -> below 0
        assert (m(x)[0, 1:] < -0.5).all()
        x[:, 18] = 0; x[:, 0] = 0.5; x[:, 7] = 1          # radar sure, LiDAR observed-free: LiDAR's free wins (dogmatic b_L = 1)
        assert (m(x) < -2).all()
        x[:, 1] = 1                                       # LiDAR occupied as well -> strongly occupied
        assert (m(x) > 3).all()
        x2 = x.clone(); x2[:, 17] = 0                     # LiDAR unavailable -> back to radar alone
        r_alone = torch.logit(torch.sigmoid(torch.logit(torch.tensor(0.5)) - m.radar_offset))
        assert torch.allclose(m(x2), r_alone.expand(1, 8, 8), atol=1e-3)
        x3 = x.clone(); x3[:, 4] = 0                      # LiDAR absent -> same
        assert torch.allclose(m(x3), m(x2), atol=1e-4)
        mb = EvidentialFusion(b_lidar=0.6)                # credibility 0.6: LiDAR's free no longer vetoes a sure radar
        xb = x.clone(); xb[:, 1] = 0
        assert (mb(xb) > m(xb)).all()
        xs = x.clone(); xs[:, 1] = 0; xs[:, 7] = 0        # shadowed, not occupied: unknown (c_shadow 0) -> radar alone
        assert torch.allclose(m(xs), r_alone.expand(1, 8, 8), atol=1e-3)
        assert (EvidentialFusion(c_shadow=1.0)(xs) < -2).all()   # c_shadow 1: free like an observed cell
        xr = x.clone(); xr[:, 0] = 0.0; xr[:, 1] = 0; xr[:, 7] = 0   # radar blocked (max p < P_ALIVE), LiDAR shadowed: no evidence
        assert torch.allclose(m(xr), torch.zeros(1, 8, 8), atol=1e-3)
        xr[0, 0, 0, 0] = 0.5                                          # one strong radar cell: radar alive, the rest free
        assert (m(xr)[0, 1:] < -1.5).all()
        # D*-v2: reach gone (x[17] = 0) -> no free evidence; a return still counts with occ_floor 1, not with 0
        xv = x.clone(); xv[:, 17] = 0; xv[:, 7] = 1; xv[:, 1] = 0            # observed, no return, no reach
        v0, v1 = EvidentialFusion(layout="physics_v2"), EvidentialFusion(layout="physics_v2", occ_floor=1.0)
        assert torch.allclose(v0(xv), r_alone.expand(1, 8, 8), atol=1e-3) and torch.allclose(v1(xv), r_alone.expand(1, 8, 8), atol=1e-3)
        xv[:, 1] = 1                                                          # a return: v1 trusts it, v0 does not
        assert torch.allclose(v0(xv), r_alone.expand(1, 8, 8), atol=1e-3) and (v1(xv) > 3).all()
        xv[:, 17] = 1; xv[:, 1] = 0                                           # reach back: free evidence as in v1
        assert (v0(xv) < -2).all() and (v1(xv) < -2).all()
        o, f, k = dempster([(torch.tensor(0.9), torch.tensor(0.0)), (torch.tensor(0.0), torch.tensor(0.9))])
        assert abs(k.item() - 0.81) < 1e-6 and abs(o.item() - f.item()) < 1e-6
        print("selftest ok")
        return
    if a.init:
        cfg = yaml.safe_load(open(REPO / a.config))
        from fusion.model import build
        model = build(cfg["model"], cfg.get("inputs", "physics_p10"))
        run_dir = DATA / "results/fusion" / a.run / f"fold_{a.fold}"
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), run_dir / "best.pt")
        (run_dir / "trained.ok").touch()
        json.dump({"note": "D*: no training; parameters from fusion/evidential.py --pick", "model": cfg["model"]},
                  open(run_dir / "init.json", "w"), indent=2)
        print("->", run_dir / "best.pt")


if __name__ == "__main__":
    main()
