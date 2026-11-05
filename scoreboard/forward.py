"""Tier 2 forward passes: per-cell logits of CAPRA (raa_*), GRLF (ralf) and GRT (docs/designs/scoreboard-data.md). Retrains nothing. Writes under
scoreboard/logits, or scoreboard/pilot with --pilot. Every (method, mode, key, trace) shard is skipped once finished.

  python -m scoreboard.forward --stage raa --split test --fold fifth         # after the pilot passed
  python -m scoreboard.forward --stage ralf --split val --fold fifth
  python -m scoreboard.forward --stage raa --split test --fold fifth --pilot
  SCOREBOARD_PROFILE=v31 python -m scoreboard.forward --stage head --method unet --split test --fold fifth   # protocol v3.1: weights from runs/, no GRT shards, ledger kept by the driver
"""
import argparse
import json
import sys
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from iq1m_paths import DATA as PATHS_DATA, STRIDE
from scoreboard import store
from scoreboard.defs import DATA, FOLDS, FOV_COLS, GATE_STRIDE, MODE_DROP, PROFILE, REPO, ROOT, SCEN, SEEDS, assign_rows, dev_only, input_key, run_dir, stored_columns

sys.path.insert(0, str(REPO / "bev"))
PILOT_STRIDE = 80
V31 = PROFILE == "v31"


def _charge(stage: str, seconds: float) -> None:
    """Under protocol v3.1 the driver charges every GPU step, failed ones too, so nothing counts twice."""
    if not V31:
        store.gpu_add(stage, seconds)


def _weights(path: Path) -> dict:
    """What a v3.1 shard records about its model; v31_check refuses a path outside this store's runs/."""
    return {"weights_path": str(path), "weights_sha256": store.sha256_file(path)} if V31 else {}


def _levels(lg: torch.Tensor, fov: torch.Tensor) -> np.ndarray:
    """logit [B, 1024, 256] -> uint8 [B, 638, 256]: same bins as scoreboard.defs.quantise, on the GPU."""
    return ((lg[:, fov].double() + 10.0) * 10.0).ceil().sub(1).clamp(0, 255).to(torch.uint8).cpu().numpy()


def plan() -> dict:
    """Written by scoreboard.pilot after a passing pilot: what the full passes store."""
    f = ROOT / "plan.json"
    if not f.exists():
        raise SystemExit(f"{f} is missing: run the pilot first (scoreboard.pilot)")
    return json.load(open(f))


def test_stride(p: dict, seed: int | None) -> int:
    """Test shards keep every `stride`-th GT row; a seed named in `seed_stride` keeps a coarser multiple of it, so its rows are a subset of seed 0's (disk, design "Seed 1")."""
    s = int(p.get("seed_stride", {}).get(str(seed), p["stride"])) if seed is not None else int(p["stride"])
    if s % int(p["stride"]):
        raise SystemExit(f"seed {seed}: stride {s} is not a multiple of {p['stride']}")
    return s


class Out:
    """The folder a shard goes to and the writers of the current pass."""

    def __init__(self, base: Path, split: str, fold: str, skip: list) -> None:
        self.base, self.split, self.fold, self.skip = base, split, fold, skip

    def folder(self, method: str, mode: str | None, seed: int | None, key: str, trace: str) -> Path:
        t = trace.replace("/", "_")
        if method == "grt":
            return self.base / self.split / self.fold / "grt" / key / t
        return self.base / self.split / self.fold / f"s{seed}" / f"{method}_{mode}" / key / t

    def skipped(self, method: str, mode: str, seed: int) -> bool:
        return f"{method}_{mode}" in self.skip or f"{method}_{mode}:s{seed}" in self.skip


# ----- CAPRA, GRT tokens -----

def _raa_models(fold: str, dev: str) -> dict:
    import fusion.raa_protocol as RP  # sets the formal LiDAR prefix (u_) and the ring minimum, as protocol v3
    un = RP.load_unpatch(dev)
    models, weights = {}, {}
    for kind in ("rc", "rcl"):
        for seed in SEEDS:
            m = RP.TokenAdapter(un) if kind == "rc" else RP.TL.TokenAdapterL(un)
            f = run_dir(f"raa_{kind}", fold, seed) / "adapter.pt"
            m.load_state_dict(torch.load(f, map_location=dev), strict=False)
            models[(kind, seed)] = m.to(dev).eval()
            weights[(kind, seed)] = _weights(f)
    return {"models": models, "unpatch": un, "RP": RP, "weights": weights}


@torch.no_grad()
def raa_test(fold: str, out: Out, stride: int, dev: str, only_radar: list | None = None, only_modes: list | None = None, only_kinds: tuple = ("rc", "rcl")) -> None:
    mm = _raa_models(fold, dev)
    models, un, RP, weights = mm["models"], mm["unpatch"], mm["RP"], mm["weights"]
    TL, TS = RP.TL, RP.TS
    fov = torch.from_numpy(FOV_COLS).to(dev)
    cols = stored_columns()
    rows_of = {k: (f"raa_{k}", {mo: r for (m, mo), r in cols.items() if m == f"raa_{k}" and (not only_modes or mo in only_modes)}) for k in only_kinds}
    pool = ThreadPool(8)
    for rv in sorted({s["radar"] for s in SCEN.values()}):
        if only_radar and rv not in only_radar:
            continue
        for t in dev_only(FOLDS[fold]):
            store.budget_check()
            s = RP.V2Src(t)
            n = len(s.gt)
            rows = np.arange(0, n, stride)
            ts_all = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
            lts = np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")
            assert len(ts_all) == n, (t, len(ts_all), n)
            # the work of this pass: unique maps of this radar variant not done yet
            work, seen = [], set()
            for kind, (method, modes) in rows_of.items():
                for mode, rr in modes.items():
                    for row in rr:
                        spec = SCEN[row]
                        if spec["radar"] != rv:
                            continue
                        key = input_key(row, mode)
                        for seed in SEEDS:
                            f = out.folder(method, mode, seed, key, t)
                            if (f in seen) or out.skipped(method, mode, seed) or store.logit_done(f):
                                continue
                            seen.add(f)
                            work.append((kind, seed, method, mode, key, spec, f))
            gf = out.folder("grt", None, None, f"r-{rv}", t)
            need_grt = not V31 and not store.logit_done(gf)   # v3.1 reads GRT from the old store
            if not work and not need_grt:
                continue
            t0 = time.time()
            cfg, grt, grabbed = RP.load_grt(rv, dev, 32, 12)
            loader, n2 = RP.rows_loader(cfg, t, rows)
            assert n2 == n, (t, n2, n)   # GRT's frames = the GT cache's (alignment)
            ws = {w[6]: store.LogitWriter(w[6], rows, ts_all[rows], {"method": w[2], "mode": w[3], "seed": w[1], "fold": fold, "key": w[4], "trace": t, "split": out.split, "radar": rv, "nc_derived": "hsmoke" in w[4], "stride": stride, **weights[("rc" if w[2] == "raa_rc" else "rcl", w[1])]}) for w in work}
            gw = store.LogitWriter(gf, rows, ts_all[rows], {"method": "grt", "fold": fold, "key": f"r-{rv}", "trace": t, "split": out.split, "radar": rv, "stride": stride}) if need_grt else None
            i = 0
            try:
                for batch in loader:
                    batch = RP.optree.tree_map(lambda x: x.to(dev), batch)
                    grt(grt.transform(batch))
                    q = grabbed["dec"].float()
                    rr = rows[i:i + q.shape[0]]
                    i += len(rr)
                    if gw is not None:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg = un(q)[:, 0, 0, :, :, 0].float()
                        gw.add(_levels(lg, fov))
                    camf, lidf = {}, {}

                    def cam(spec, mode):
                        if "camera" in MODE_DROP[mode]:
                            return None
                        k = (spec["camera"], str((spec.get("mix") or {}).get("camera")))
                        if k not in camf:
                            camf[k] = torch.from_numpy(np.stack(pool.map(lambda r: s.cam_feat(spec, r, lts[r]), rr))).to(dev)
                        return camf[k]

                    def lid(spec, mode):
                        if "lidar" in MODE_DROP[mode]:
                            return None
                        k = (spec["lidar"], str((spec.get("mix") or {}).get("lidar")))
                        if k not in lidf:
                            lidf[k] = torch.from_numpy(np.stack(pool.map(lambda r: s.lid_feat(spec, r, lts[r]), rr))).to(dev)
                        return lidf[k]

                    nc = torch.from_numpy(TS.NO_CAM).to(dev)[None].expand(len(rr), -1, -1)
                    nl = torch.from_numpy(TL.NO_LID).to(dev)[None].expand(len(rr), -1, -1)
                    for kind, seed, method, mode, key, spec, f in work:
                        c = cam(spec, mode)
                        c = nc if c is None else c
                        args = [q, c]
                        if kind == "rcl":
                            l = lid(spec, mode)
                            args.append(nl if l is None else l)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg = models[(kind, seed)](*args).float()
                        ws[f].add(_levels(lg, fov))
                assert i == len(rows), (i, len(rows))
            except BaseException:
                for w in list(ws.values()) + ([gw] if gw else []):
                    w.abort()
                raise
            for w in ws.values():
                w.close()
            if gw:
                gw.close()
            del grt
            torch.cuda.empty_cache()
            _charge(f"raa_test_{fold}_{rv}_{t}", time.time() - t0)
            print(f"RAA {fold} {t} radar {rv}: {len(work)} maps + grt {need_grt} on {len(rows)} frames in {time.time() - t0:.0f}s", flush=True)


class RaaVal(Dataset):
    """Validation frames of one trace in one view: tokens from the token caches, all input variants (protocol v3 preprocessing)."""

    def __init__(self, s, frames, view, RP) -> None:
        self.s, self.frames, self.view, self.RP = s, frames, view, RP

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, k: int):
        _, row, scen = self.frames[k]
        scen = "clean" if self.view == "clean" else scen
        rv = self.RP.TS.radar_variant(scen)
        base = rv
        return (torch.from_numpy(self.s.tokens(rv, row)), torch.from_numpy(self.s.camera("tc_" + scen, row)), torch.from_numpy(self.s.lidar("u_" + base, row)))


@torch.no_grad()
def raa_val(fold: str, out: Out, dev: str, limit: int | None) -> None:
    mm = _raa_models(fold, dev)
    models, un, RP, weights = mm["models"], mm["unpatch"], mm["RP"], mm["weights"]
    fov = torch.from_numpy(FOV_COLS).to(dev)
    val = assign_rows(fold, "val")
    if limit:
        val = val[::max(1, len(val) // limit)]
    by = {}
    for x in val:
        by.setdefault(x[0], []).append(x)
    for view in ("assigned", "clean"):
        oview = Out(out.base, f"val_{view}", fold, out.skip)
        for t, frames in by.items():
            store.budget_check()
            frames = sorted(frames, key=lambda x: x[1])
            s = RP.V2Src(t)
            rows = np.array([x[1] for x in frames])
            scen = np.array(["clean" if view == "clean" else x[2] for x in frames])
            ts_all = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
            rcl_modes = ("CLR", "CR", "R") if V31 else ("CLR", "CR")     # v3 did not store R mode of RAA (R+C+L) on validation
            specs = [("rc", s, "raa_rc", mo) for s in SEEDS for mo in ("CR", "R")] + [("rcl", s, "raa_rcl", mo) for s in SEEDS for mo in rcl_modes]
            work = [w for w in specs if not store.logit_done(oview.folder(w[2], w[3], w[1], view, t))]
            gf = oview.folder("grt", None, None, view, t)
            need_grt = not V31 and not store.logit_done(gf)
            if not work and not need_grt:
                continue
            t0 = time.time()
            ws = {w: store.LogitWriter(oview.folder(w[2], w[3], w[1], view, t), rows, ts_all[rows], {"method": w[2], "mode": w[3], "seed": w[1], "fold": fold, "key": view, "trace": t, "split": oview.split, "scen": scen.tolist(), **weights[(w[0], w[1])]}) for w in work}
            gw = store.LogitWriter(gf, rows, ts_all[rows], {"method": "grt", "fold": fold, "key": view, "trace": t, "split": oview.split, "scen": scen.tolist()}) if need_grt else None
            try:
                for q, c, l in DataLoader(RaaVal(s, frames, view, RP), batch_size=32, num_workers=8):
                    q, c, l = q.to(dev).float(), c.to(dev), l.to(dev)
                    nc = torch.from_numpy(RP.TS.NO_CAM).to(dev)[None].expand(len(q), -1, -1)
                    nl = torch.from_numpy(RP.TL.NO_LID).to(dev)[None].expand(len(q), -1, -1)
                    if gw:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg = un(q)[:, 0, 0, :, :, 0].float()
                        gw.add(_levels(lg, fov))
                    for w in work:
                        kind, seed, _, mode = w
                        args = [q, nc if "camera" in MODE_DROP[mode] else c]
                        if kind == "rcl":
                            args.append(nl if "lidar" in MODE_DROP[mode] else l)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg = models[(kind, seed)](*args).float()
                        ws[w].add(_levels(lg, fov))
            except BaseException:
                for w in list(ws.values()) + ([gw] if gw else []):
                    w.abort()
                raise
            for w in ws.values():
                w.close()
            if gw:
                gw.close()
            _charge(f"raa_val_{fold}_{view}_{t}", time.time() - t0)
            print(f"RAA val {fold} {view} {t}: {len(rows)} frames in {time.time() - t0:.0f}s", flush=True)


# ----- GRLF -----

def recipe_of(method: str) -> Path:
    return REPO / "configs/fusion" / ("g1r_v1.yaml" if method == "ralf" else f"v31_{method}.yaml")


def _head_models(method: str, fold: str, dev: str) -> tuple:
    """The g1_protocol-type heads: GRLF and the U-Net-type baselines, each with its recipe bound in fusion.g1_protocol (loader workers fork after this)."""
    from fusion import g1_protocol as G1
    G1.use_recipe(recipe_of(method))
    models, weights = {}, {}
    for seed in SEEDS:
        f = run_dir(method, fold, seed) / "best.pt"
        m = G1.build(G1.CFG["model"], G1.INPUTS).to(dev)
        m.load_state_dict(torch.load(f, map_location=dev))
        models[seed], weights[seed] = m.eval(), _weights(f)
    return models, weights, G1


@torch.no_grad()
def ralf_test(fold: str, out: Out, stride: int, dev: str, gates: bool, only_row: list | None = None, method: str = "ralf", only_modes: list | None = None) -> None:
    from fusion.dataset import FusionEvalSet, Item, TraceCache, build_input, fov_columns, to_uint8
    from fusion.train import gpu_input
    models, weights, G1 = _head_models(method, fold, dev)
    CFG, INPUTS, drop_channels = G1.CFG, G1.INPUTS, G1.drop_channels
    no_radar = bool(CFG.get("no_radar"))
    fov_cfg = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    fovm = fov_columns(fov_cfg["az_min"], fov_cfg["az_max"])
    fov = torch.from_numpy(FOV_COLS).to(dev)
    caches = {t: TraceCache(DATA / "cache", t) for t in dev_only(FOLDS[fold])}
    cols = stored_columns()
    modes = [mo for (m, mo) in cols if m == method and (not only_modes or mo in only_modes)]
    done_this_run = set()
    for row, spec in SCEN.items():
        if only_row and row not in only_row:
            continue
        if no_radar:
            spec = {**spec, "radar": None}
        if not any("lidar" not in MODE_DROP[m] for m in modes):    # no mode here keeps LiDAR (the gates): do not read it
            spec = {**spec, "lidar": None}
        for t in FOLDS[fold]:
            store.budget_check()
            c = caches[t]
            rows = np.arange(0, len(c.ts), stride)
            ts = c.ts[rows]
            work = []
            for mode in modes:
                if row not in cols[(method, mode)]:
                    continue
                key = input_key(row, mode)
                for seed in SEEDS:
                    f = out.folder(method, mode, seed, key, t)
                    if f in done_this_run or out.skipped(method, mode, seed) or store.logit_done(f):
                        continue
                    done_this_run.add(f)
                    work.append((seed, mode, key, f))
            if not work:
                continue
            t0 = time.time()
            ws = {w[3]: store.LogitWriter(w[3], rows, ts, {"method": method, "mode": w[1], "seed": w[0], "fold": fold, "key": w[2], "trace": t, "split": out.split, "nc_derived": "hsmoke" in w[2], "stride": stride, **weights[w[0]]}) for w in work}
            gate_rows = np.flatnonzero(rows % GATE_STRIDE == 0)
            gate_acc = {w[3]: [] for w in work}
            try:
                ds = FusionEvalSet(caches, [Item(t, int(i)) for i in rows], spec, fovm, frozenset(), INPUTS)
                first, k0 = True, 0
                for x, _, _ in DataLoader(ds, batch_size=32, num_workers=min(10, CFG["train"]["workers"])):
                    idx = np.arange(k0, k0 + len(x))
                    k0 += len(x)
                    for seed, mode, key, f in work:
                        xm = drop_channels(x, MODE_DROP[mode])
                        if first:   # the channel-zeroing shortcut must equal building the input without those sensors, as g1_protocol.score
                            ref = to_uint8(build_input(c, 0, spec, fovm, frozenset(MODE_DROP[mode]), INPUTS, c.time(0)))
                            assert torch.equal(xm[0], ref), (row, mode)
                        m = models[seed]
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg = m(gpu_input(xm, dev)).float()
                        ws[f].add(_levels(lg, fov))
                        if gates:
                            sel = np.flatnonzero(np.isin(idx, gate_rows))
                            if len(sel):
                                w4 = torch.nn.functional.avg_pool2d(m.last_w4[torch.from_numpy(sel).to(dev)].float(), 4).mul(255).round().clamp(0, 255).to(torch.uint8)
                                gate_acc[f].append(w4.cpu().numpy())
                    first = False
            except BaseException:
                for w in ws.values():
                    w.abort()
                raise
            if gates:   # before the shards close: a finished shard is skipped on resume, which would lose its gate maps
                for seed, mode, key, f in work:
                    if gate_acc[f]:
                        store.save_npz(ROOT / "gates" / fold / f"s{seed}" / mode / f"{key}__{t.replace('/', '_')}.npz", "gate", {"method": "ralf", "mode": mode, "seed": seed, "fold": fold, "key": key, "trace": t, "order": "R, L, C, keep radar", "pool": "4 x 4, full grid"},
                                       len(gate_rows), w4=np.concatenate(gate_acc[f]), row=rows[gate_rows])
            for w in ws.values():
                w.close()
            _charge(f"{method}_test_{fold}_{row}_{t}", time.time() - t0)
            print(f"{method.upper()} {fold} {t} {row}: {len(work)} maps on {len(rows)} frames in {time.time() - t0:.0f}s", flush=True)


class RalfVal(Dataset):
    def __init__(self, c, frames, view, spec_of, fovm, inputs, build_input, to_uint8) -> None:
        self.c, self.frames, self.view, self.spec_of, self.fovm, self.inputs, self.build_input, self.to_uint8 = c, frames, view, spec_of, fovm, inputs, build_input, to_uint8

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, k: int):
        _, row, scen = self.frames[k]
        spec = self.spec_of("clean" if self.view == "clean" else scen)
        return self.to_uint8(self.build_input(self.c, row, spec, self.fovm, frozenset(), self.inputs))


@torch.no_grad()
def ralf_val(fold: str, out: Out, dev: str, limit: int | None, method: str = "ralf", only_modes: list | None = None) -> None:
    from fusion.dataset import TraceCache, build_input, fov_columns, to_uint8
    from fusion.train import gpu_input
    models, weights, G1 = _head_models(method, fold, dev)
    INPUTS, drop_channels, spec_of = G1.INPUTS, G1.drop_channels, G1.spec_of
    modes = [mo for (m, mo) in stored_columns() if m == method and (not only_modes or mo in only_modes)]
    fov_cfg = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    fovm = fov_columns(fov_cfg["az_min"], fov_cfg["az_max"])
    fov = torch.from_numpy(FOV_COLS).to(dev)
    val = assign_rows(fold, "val")
    if limit:
        val = val[::max(1, len(val) // limit)]
    by = {}
    for x in val:
        by.setdefault(x[0], []).append(x)
    for view in ("assigned", "clean"):
        oview = Out(out.base, f"val_{view}", fold, out.skip)
        for t, frames in by.items():
            store.budget_check()
            frames = sorted(frames, key=lambda x: x[1])
            rows = np.array([x[1] for x in frames])
            scen = np.array(["clean" if view == "clean" else x[2] for x in frames])
            c = TraceCache(DATA / "cache", t)
            work = [(s, m) for s in SEEDS for m in modes if not store.logit_done(oview.folder(method, m, s, view, t))]
            if not work:
                continue
            t0 = time.time()
            ws = {w: store.LogitWriter(oview.folder(method, w[1], w[0], view, t), rows, c.ts[rows], {"method": method, "mode": w[1], "seed": w[0], "fold": fold, "key": view, "trace": t, "split": oview.split, "scen": scen.tolist(), **weights[w[0]]}) for w in work}
            try:
                for x in DataLoader(RalfVal(c, frames, view, spec_of, fovm, INPUTS, build_input, to_uint8), batch_size=32, num_workers=6):
                    for w in work:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg = models[w[0]](gpu_input(drop_channels(x, MODE_DROP[w[1]]), dev)).float()
                        ws[w].add(_levels(lg, fov))
            except BaseException:
                for w in ws.values():
                    w.abort()
                raise
            for w in ws.values():
                w.close()
            _charge(f"{method}_val_{fold}_{view}_{t}", time.time() - t0)
            print(f"{method.upper()} val {fold} {view} {t}: {len(rows)} frames in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=["raa", "ralf", "head"])
    ap.add_argument("--method", default="ralf", help="--stage head: ralf, cl, entropy, raf, unet; ignored by raa")
    ap.add_argument("--only-modes", nargs="+", help="these modes only (the gates)")
    ap.add_argument("--only-kinds", nargs="+", help="raa: rc, rcl (the gates)")
    ap.add_argument("--split", required=True, choices=["test", "val"])
    ap.add_argument("--fold", required=True, choices=list(FOLDS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--only-radar", nargs="+", help="raa test: these radar variants only")
    ap.add_argument("--only-row", nargs="+", help="ralf test: these rows only")
    a = ap.parse_args()
    if STRIDE != 4:
        raise SystemExit(f"IQ1M_STRIDE={STRIDE}: the scoreboard's frames need IQ1M_STRIDE=4 (bev/grt_tokens_rows.py)")
    if PATHS_DATA.resolve() != DATA.resolve():
        raise SystemExit(f"two data roots: {PATHS_DATA} for the fusion code, {DATA} for the scoreboard; set IQ1M_DATA")
    if V31 and ROOT.resolve() == (DATA / "scoreboard").resolve():
        raise SystemExit(f"SCOREBOARD_PROFILE=v31 must not write to the old store {ROOT}")
    if a.pilot:
        base, stride, skip, limit = ROOT / "pilot" / "logits", PILOT_STRIDE, [], 100
    else:
        p = plan()
        if V31:
            store.check_code(p)
        strides = {test_stride(p, s) for s in SEEDS}
        if len(strides) > 1:
            raise SystemExit(f"seeds {SEEDS} have different test strides {sorted(strides)}: run one seed per call (SCOREBOARD_SEEDS)")
        base, stride, skip, limit = ROOT / "logits", strides.pop(), p.get("skip", []), None
    assert stride % 2 == 0 or stride == 1
    out = Out(base, a.split, a.fold, skip)
    method = a.method if a.stage == "head" else "ralf"
    kinds = tuple(a.only_kinds or ("rc", "rcl"))
    if a.split == "test":
        if a.stage == "raa":
            raa_test(a.fold, out, stride, a.device, a.only_radar, a.only_modes, kinds)
        else:
            ralf_test(a.fold, out, stride, a.device, gates=(not a.pilot and not V31), only_row=a.only_row, method=method, only_modes=a.only_modes)
    elif a.stage == "raa":
        raa_val(a.fold, out, a.device, limit)
    else:
        ralf_val(a.fold, out, a.device, limit, method, a.only_modes)
    print(f"FORWARD {a.stage} {method if a.stage == 'head' else ''} {a.split} {a.fold} DONE", flush=True)


if __name__ == "__main__":
    main()
