"""Protocol v3 development-fold report (10/18; docs/experiments.md "Protocol v3 (10/18)").

  singles   R / C / L on the 31 scenarios of every development test trace: Chamfer and F@0.5 m per frame
            (R = GRT prob >= 3/255, the R1 anchor's operating point; C = trained camera; L = u_* LiDAR; a sector mix as in
            RALF / RAA), results/chamfer/v3_single_<S>_<scenario>/<trace>/metrics.npz (CPU)
  report    results/sweep/protocol_v3_report.md: per fold and seed, the four tiers (every row, macro mean, worst row) for
            R, C, L, RALF (R+C), RAA (R+C), RALF (R+C+L), RAA (R+C+L); seeds as mean ± range; claim 1 and claim 2 with
            paired block bootstraps (10 s blocks over the fold's test traces, 2,000 resamples); the feasibility checks;
            Table 5 (heads and the training-free student) and the ranking question.

  python scripts/protocol_v3_report.py singles
  python scripts/protocol_v3_report.py report
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from iq1m_paths import DATA  # noqa: E402

C = DATA / "results/chamfer"
CFG = yaml.safe_load(open(REPO / "configs/fusion/g1r_v1.yaml"))
SCEN = CFG["scenarios"] | CFG["eval_scenarios"]
FOLDS = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
SEEDS = (0, 1)
TIERS = {
    "0 clean": ["clean"],
    "1 seen S2–S3": [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (2, 3)] + ["lsector_s2", "lsector_s3", "lidar_dropout"],
    "2 unseen S1 / S4": [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (1, 4)] + ["lsector_s1", "lsector_s4", "smokeplume_s4", "night4_lsector3"],
    "3 unseen simulator": ["hsmoke_s2", "hsmoke_s3", "hsmoke_s4"],
}
LFAIL = [("clean_CLR", "clean", "CLR"), ("clean_noL", "clean", "CR")] + [(f"lsector_s{l}", f"lsector_s{l}", "CLR") for l in (2, 3, 4)] + \
        [("lidar_dropout", "lidar_dropout", "CLR"), ("night4_lsector3", "night4_lsector3", "CLR")] + \
        [(f"{p}smoke_s{l}", f"{p}smoke_s{l}", "CLR") for p in ("", "h") for l in (2, 3, 4)] + [("mud_s3", "mud_s3", "CLR"), ("rain_s3", "rain_s3", "CLR")]
OWN = ["lsector_s2", "lsector_s3", "lsector_s4", "lidar_dropout", "night4_lsector3", "smoke_s2", "smoke_s3", "smoke_s4", "mud_s3", "rain_s3"]
CLAIM1_ROWS = [f"{c}_s{l}" for c in ("night", "rain", "snow", "smoke", "mud") for l in (2, 3)]
DET_ROWS = ["clean", "night_s3", "smoke_s3", "mud_s3", "rain_s3", "lsector_s3", "hsmoke_s3", "lidar_dropout"]
NB, BLOCK_S = 2000, 10.0


def name(method: str, fold: str, seed: int, scen: str, mode: str) -> str | None:
    if method == "ralf":
        return f"fusion_g1r_{fold}_s{seed}_{scen}_{mode}"
    if method in ("raa_rc", "raa_rcl"):
        return f"{method}_{fold}_s{seed}_{scen}_{mode}"
    return f"v3_single_{method}_{scen}"                     # R / C / L: seed-independent


def load(n: str, traces: list):
    z = [C / n / t / "metrics.npz" for t in traces]
    for p in z:
        if p.is_symlink() and not p.exists():  # not "never computed": a broken path must not empty a report cell
            raise FileNotFoundError(f"{p} is a dangling link to {os.readlink(p)}")
    if not all(p.exists() for p in z):
        return None
    z = [np.load(p) for p in z]
    return {t: (a["ts"], a["chamfer_m"], a["f05"] if "f05" in a else None) for t, a in zip(traces, z)}


# ----- singles -----

def _single(args):
    import torch  # noqa: F401  (eval.fscore_eval imports it)
    from augment.lidar_corrupt import sector_mask
    from eval.fscore_eval import ChamferF
    from fusion.token_adapter import FOVM, N_RNG, RES
    sensor, spec, trace, out = args
    if (out / "metrics.npz").exists():
        return out
    gt = np.load(DATA / "cache/lidar_bev/clean" / trace / "occ.npy", mmap_mode="r")
    ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")
    lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    key = {"R": "radar", "C": "camera", "L": "lidar"}[sensor]
    sub = {"R": "radar_bev", "C": "camera_bev", "L": "lidar_bev"}[sensor]
    v, mix = spec[key], (spec.get("mix") or {}).get(key)
    if v == "full_dropout":
        arr = None
    else:
        arr = np.load(DATA / "cache" / sub / v / trace / ("prob.npy" if sensor == "R" else "occ.npy"), mmap_mode="r")
    arr2 = None if mix is None else np.load(DATA / "cache" / sub / mix / trace / "occ.npy", mmap_mode="r")
    valid = DATA / "cache" / sub / str(v) / trace / "valid.npy"
    valid = np.load(valid) if valid.exists() else None
    cf = ChamferF(0.5 / RES)
    res = np.zeros((len(gt), 3))
    for i in range(len(gt)):
        g = np.unpackbits(np.asarray(gt[i]), axis=-1, count=N_RNG).astype(bool) & FOVM[:, None]
        if arr is None or (valid is not None and not valid[i]):
            p = np.zeros_like(g)
        elif sensor == "R":
            p = np.asarray(arr[i]) >= 3
        else:
            p = np.unpackbits(np.asarray(arr[i]), axis=-1, count=N_RNG).astype(bool)
        if arr2 is not None:
            cols = sector_mask(float(lts[i]), float(spec["mix"]["sector_deg"]))
            p[cols] = np.unpackbits(np.asarray(arr2[i]), axis=-1, count=N_RNG).astype(bool)[cols]
        res[i] = cf.frame(p & FOVM[:, None], g)
    pr, rc = res[:, 1], res[:, 2]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "metrics.npz", chamfer_m=res[:, 0] * RES, chamfer_bins=res[:, 0], p05=pr, r05=rc,
                        f05=np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-9), 0.0), ts=ts)
    return out


def link_metrics(out: Path, src: Path) -> None:
    """out/metrics.npz -> src/metrics.npz (same input as an earlier scenario); a relative link, kept if one is already there."""
    out.mkdir(parents=True, exist_ok=True)
    if not os.path.lexists(out / "metrics.npz"):
        (out / "metrics.npz").symlink_to(os.path.relpath(src / "metrics.npz", out))


def singles() -> None:
    jobs, seen = [], {}
    for scen, spec in SCEN.items():
        for s, key in (("R", "radar"), ("C", "camera"), ("L", "lidar")):
            k = (s, spec[key], str((spec.get("mix") or {}).get(key)))
            for t in sum(FOLDS.values(), []):
                out = C / f"v3_single_{s}_{scen}" / t
                if (s, t, k) in seen:      # same input as an earlier scenario: link
                    link_metrics(out, seen[(s, t, k)])
                    continue
                seen[(s, t, k)] = out
                jobs.append((s, spec, t, out))
    with mp.get_context("spawn").Pool(16) as pool:
        for k, o in enumerate(pool.imap_unordered(_single, jobs)):
            if k % 20 == 0:
                print(f"{k + 1}/{len(jobs)} {o}", flush=True)


# ----- statistics -----

def blocks(data: dict) -> tuple:
    """data: trace -> ts. -> (frame block ids pooled over traces in trace order, number of blocks)."""
    ids, off = [], 0
    for t, ts in data.items():
        b = np.floor((ts - ts[0]) / BLOCK_S).astype(int)
        _, b = np.unique(b, return_inverse=True)
        ids.append(b + off)
        off += b.max() + 1
    return np.concatenate(ids), off


def resample_weights(nblocks: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, nblocks, nblocks), minlength=nblocks) for _ in range(NB)])  # [NB, B]


def boot_means(vals: np.ndarray, bid: np.ndarray, W: np.ndarray) -> np.ndarray:
    """vals [k, n] per-frame values of k series on the same frames -> [NB, k] resampled means."""
    nb = W.shape[1]
    s = np.stack([np.bincount(bid, v, nb) for v in vals])     # [k, B]
    c = np.bincount(bid, None, nb)                            # [B]
    return (W @ s.T) / (W @ c)[:, None]


def ci(x: np.ndarray) -> tuple:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def series(method, fold, seed, rows_modes):
    """-> (block ids, [k, n] Chamfer per series) aligned on the reference timestamps, or None if anything is missing."""
    tr = FOLDS[fold]
    out, ts0 = [], None
    for scen, mode in rows_modes:
        d = load(name(method, fold, seed, scen, mode), tr)
        if d is None:
            return None
        if ts0 is None:
            ts0 = {t: d[t][0] for t in tr}
        for t in tr:
            assert np.array_equal(d[t][0], ts0[t]), (method, scen, mode, t)
        out.append(np.concatenate([d[t][1] for t in tr]))
    bid, nb = blocks(ts0)
    return bid, nb, np.stack(out)


# ----- report -----

METHODS = [("R", "R", "R"), ("C", "C", "C"), ("L", "L", "L"), ("RALF (R+C)", "ralf", "CR"), ("RAA (R+C)", "raa_rc", "CR"),
           ("RALF (R+C+L)", "ralf", "CLR"), ("RAA (R+C+L)", "raa_rcl", "CLR")]


def cell(method, fold, seed, scen, mode):
    d = load(name(method, fold, seed, scen, mode), FOLDS[fold])
    if d is None:
        return None
    ch = np.concatenate([v[1] for v in d.values()])
    f = [v[2] for v in d.values()]
    return float(ch.mean()), (float(np.concatenate(f).mean()) if all(x is not None for x in f) else None)


def fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    m = np.mean(vals)
    return f"{m:.3f}" if len(vals) == 1 else f"{m:.3f} ± {(max(vals) - min(vals)) / 2:.3f}"


def tier_tables(out):
    for fold in FOLDS:
        out.append(f"\n## Fold {fold}: Chamfer (m) / F@0.5 m, mean ± half-range over seeds 0 / 1\n")
        for tier, rows in TIERS.items():
            out += [f"### Tier {tier}\n", "| row | " + " | ".join(m[0] for m in METHODS) + " |", "|---|" + "---|" * len(METHODS)]
            per = {m[0]: {s: [] for s in SEEDS} for m in METHODS}
            for r in rows:
                line = []
                for lab, meth, mode in METHODS:
                    ch, ff = [], []
                    for s in SEEDS:
                        c = cell(meth, fold, s, r, mode)
                        if c is not None:
                            ch.append(c[0]); ff.append(c[1]); per[lab][s].append(c[0])
                    ref = "†" if meth in ("L", "ralf", "raa_rcl") and mode in ("L", "CLR") and r in ("clean", "night_s2", "night_s3", "night_s1", "night_s4") else ""
                    line.append(f"{fmt(ch)} / {fmt(ff)}{ref}" if ch else "—")
                out.append(f"| {r} | " + " | ".join(line) + " |")
            for agg, fn in (("macro mean", np.mean), ("worst row", np.max)):
                line = []
                for lab, *_ in METHODS:
                    v = [fn(per[lab][s]) for s in SEEDS if len(per[lab][s]) == len(rows)]
                    line.append(fmt(v))
                out.append(f"| **{agg}** | " + " | ".join(line) + " |")
            out.append("")
    out.append("† LiDAR not degraded: L and R+C+L are reference only (LiDAR-oracle rule).\n")


def claims(out, summary):
    out.append("\n## Claim 1 — RAA (R+C) vs RALF (R+C)\n")
    out += ["| fold | seed | night-S3 regret vs R: RAA / RALF (bar ≤ +0.10) | rows C+R ≤ min(R, C) (of 11, tiers 0–1): RAA / RALF | tier-0/1 rows RAA − RALF resolved better / worse / unresolved |",
            "|---|---|---|---|---|"]
    for fold in FOLDS:
        for s in SEEDS:
            r_n3 = cell("R", fold, s, "night_s3", "R")
            a_n3, b_n3 = cell("raa_rc", fold, s, "night_s3", "CR"), cell("ralf", fold, s, "night_s3", "CR")
            if None in (r_n3, a_n3, b_n3):
                out.append(f"| {fold} | {s} | not finished | | |"); continue
            cnt = {}
            for meth in ("raa_rc", "ralf"):
                k = 0
                for r in ["clean"] + CLAIM1_ROWS:
                    a, rr, cc = cell(meth, fold, s, r, "CR"), cell("R", fold, s, r, "R"), cell("C", fold, s, r, "C")
                    k += a is not None and a[0] <= min(rr[0], cc[0])
                cnt[meth] = k
            sr = series("raa_rc", fold, s, [(r, "CR") for r in ["clean"] + CLAIM1_ROWS])
            sb = series("ralf", fold, s, [(r, "CR") for r in ["clean"] + CLAIM1_ROWS])
            bid, nb, va = sr
            W = resample_weights(nb)
            d = boot_means(va - sb[2], bid, W)
            res = [ci(d[:, j]) for j in range(d.shape[1])]
            better, worse = sum(h < 0 for _, h in res), sum(l > 0 for l, _ in res)
            summary.setdefault("claim1", {})[f"{fold}_s{s}"] = {"regret_raa": a_n3[0] - r_n3[0], "regret_ralf": b_n3[0] - r_n3[0], "rows": cnt,
                                                                "row_ci": dict(zip(["clean"] + CLAIM1_ROWS, res))}
            out.append(f"| {fold} | {s} | {a_n3[0] - r_n3[0]:+.3f} / {b_n3[0] - r_n3[0]:+.3f} | {cnt['raa_rc']} / {cnt['ralf']} | {better} / {worse} / {len(res) - better - worse} |")
    out.append("\n## Claim 2 — RAA (R+C+L) vs RALF (R+C+L) on the 15-row LiDAR-failure set (negative = RAA better; CI must exclude 0 on every fold and seed)\n")
    out += ["| fold | seed | worst row RAA / RALF | worst-row Δ [95 % CI] | 15-row mean RAA / RALF | mean Δ [95 % CI] | holds |", "|---|---|---|---|---|---|---|"]
    holds = []
    for fold in FOLDS:
        for s in SEEDS:
            rm = [(sc, m) for _, sc, m in LFAIL]
            a, b = series("raa_rcl", fold, s, rm), series("ralf", fold, s, rm)
            if a is None or b is None:
                out.append(f"| {fold} | {s} | not finished | | | | |"); holds.append(None); continue
            bid, nb, va = a
            W = resample_weights(nb)
            ma, mb = boot_means(va, bid, W), boot_means(b[2], bid, W)
            wa, wb = va.mean(1).max(), b[2].mean(1).max()
            dw, dm = ma.max(1) - mb.max(1), ma.mean(1) - mb.mean(1)
            cw, cm = ci(dw), ci(dm)
            ok = cw[1] < 0 and cm[1] < 0
            holds.append(ok)
            summary.setdefault("claim2", {})[f"{fold}_s{s}"] = {"worst": [float(wa), float(wb)], "worst_ci": cw, "mean": [float(va.mean()), float(b[2].mean())], "mean_ci": cm}
            out.append(f"| {fold} | {s} | {wa:.3f} / {wb:.3f} | {wa - wb:+.3f} [{cw[0]:+.3f}, {cw[1]:+.3f}] | {va.mean():.3f} / {b[2].mean():.3f} | {va.mean() - b[2].mean():+.3f} [{cm[0]:+.3f}, {cm[1]:+.3f}] | {'yes' if ok else '**no**'} |")
    verdict = "holds" if holds and all(h is True for h in holds) else ("does not hold" if any(h is False for h in holds) else "pending")
    out.append(f"\n**Claim 2 {verdict}** (pre-registered: CIs exclude 0 on all three folds and both seeds).\n")
    out.append("\n### Feasibility checks (not claims): RAA (R+C+L) vs RAA (R+C) of the same seed\n")
    out += ["| fold | seed | Hahner S3 Δ (≤ +0.10) | own rows within +0.01 (≥ 8 / 10) | L absent Δ (≤ +0.01) |", "|---|---|---|---|---|"]
    for fold in FOLDS:
        for s in SEEDS:
            ref = lambda r: cell("raa_rc", fold, s, {"lsector_s2": "clean", "lsector_s3": "clean", "lsector_s4": "clean", "lidar_dropout": "clean",  # noqa: E731
                                                     "night4_lsector3": "night_s4"}.get(r, r), "CR")
            h, hr = cell("raa_rcl", fold, s, "hsmoke_s3", "CLR"), cell("raa_rc", fold, s, "smoke_s3", "CR")
            la, lr_ = cell("raa_rcl", fold, s, "clean", "CR"), cell("raa_rc", fold, s, "clean", "CR")
            if None in (h, hr, la, lr_):
                out.append(f"| {fold} | {s} | not finished | | |"); continue
            own = sum((cell("raa_rcl", fold, s, r, "CLR")[0] - ref(r)[0]) <= 0.01 for r in OWN)
            out.append(f"| {fold} | {s} | {h[0] - hr[0]:+.3f} | {own} / 10 | {la[0] - lr_[0]:+.3f} |")


def detection(out, summary):
    sys.path.insert(0, str(REPO))
    from detect.bev_box_head import GROUPS, RADIUS
    meths = [("R", "r", "R", "R"), ("RALF (R+C)", "ralf_rc", "ralf", "CR"), ("RAA (R+C)", "raa_rc", "raa_rc", "CR"),
             ("RALF (R+C+L)", "ralf_rcl", "ralf", "CLR"), ("RAA (R+C+L)", "raa_rcl", "raa_rcl", "CLR")]
    out.append("\n## Table 5 — detection against the OpenBox teacher (head / training-free student), VRU @ 1 m, vehicle @ 2 m; mean ± half-range over seeds\n")
    for fold in FOLDS:
        out += [f"### Fold {fold}\n", "| row | method | VRU R / P (head) | VRU AP | vehicle R / P (head) | vehicle AP | student VRU R / P | student vehicle R / P |",
                "|---|---|---|---|---|---|---|---|"]
        for row in DET_ROWS:
            for lab, m, *_ in meths:
                js = [DATA / "results/det3d" / f"head_{m}_{fold}_s{s}.json" for s in SEEDS]
                js = [json.load(open(j))["test"].get(row) for j in js if j.exists()]
                js = [j for j in js if j]
                if not js:
                    continue
                g = lambda who, gr, k: fmt([j[who][gr][f"{k}@{RADIUS[gr]}"] for j in js])  # noqa: E731
                ref = " †" if js[0]["reference_only"] else ""
                out.append(f"| {row} | {lab}{ref} | {g('head', 'vru', 'recall')} / {g('head', 'vru', 'precision')} | {g('head', 'vru', 'AP')} | "
                           f"{g('head', 'vehicle', 'recall')} / {g('head', 'vehicle', 'precision')} | {g('head', 'vehicle', 'AP')} | "
                           f"{g('student', 'vru', 'recall')} / {g('student', 'vru', 'precision')} | {g('student', 'vehicle', 'recall')} / {g('student', 'vehicle', 'precision')} |")
        out.append("")
    ranking(out, summary, meths, GROUPS, RADIUS)


def frame_stats(run: str, row: str, traces: list, sel: dict, groups, radius):
    """Per frame and class: (tp, n_pred, n_teacher) at the selected settings; ts per frame."""
    from detect.head_v3 import _unflat, nms, teacher
    ts_all, st = [], {g: [] for g in groups}
    for t in traces:
        z = np.load(DATA / "results/det3d" / run / "raw" / f"{row}__{t.replace('/', '_')}.npz")
        rows = z["rows"].tolist()
        hb = _unflat(z["head"], len(rows))
        tt = teacher(t)
        lts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")
        keep = [i for i, r in enumerate(rows) if r in tt]
        ts_all.append(lts[[rows[i] for i in keep]])
        for g in groups:
            for i in keep:
                ps = [p for p in nms(hb[i], {h: sel[h]["nms"] for h in groups}) if p[0] == g and p[1] >= sel[g]["thr"]]
                ps.sort(key=lambda p: -p[1])
                tb = np.array([[b[1], b[2]] for b in tt[rows[i]] if b[0] == g]).reshape(-1, 2)
                used, tp = np.zeros(len(tb), bool), 0
                for p in ps:
                    if not len(tb):
                        break
                    d = np.hypot(tb[:, 0] - p[2], tb[:, 1] - p[3]); d[used] = np.inf
                    j = int(d.argmin())
                    if d[j] < radius[g]:
                        used[j] = True; tp += 1
                st[g].append((tp, len(ps), len(tb)))
    return dict(zip(traces, ts_all)), {g: np.array(v, float).T for g, v in st.items()}


def ranking(out, summary, meths, groups, radius):
    """Does detection rank the methods differently from Chamfer? Per row and method pair: Δ Chamfer and Δ (recall x
    precision) per class, paired block bootstrap; 'differs' = some pair resolved in opposite directions."""
    out.append("\n## Ranking question — detection vs Chamfer (paired block bootstrap; + = first method worse in Chamfer / better in R×P)\n")
    out += ["| fold | seed | row | pair | Δ Chamfer [CI] | Δ VRU R×P [CI] | Δ vehicle R×P [CI] | opposite |", "|---|---|---|---|---|---|---|---|"]
    n_opp = 0
    for fold, traces in FOLDS.items():
        for s in SEEDS:
            for row in DET_ROWS:
                got = {}
                for lab, m, meth, mode in meths:
                    run = f"head_{m}_{fold}_s{s}"
                    j = DATA / "results/det3d" / f"{run}.json"
                    if not j.exists() or row not in json.load(open(j))["test"]:
                        continue
                    if json.load(open(j))["test"][row]["reference_only"]:
                        continue
                    sel = json.load(open(j))["selection"]["head"]
                    d = load(name(meth, fold, s, row, mode), traces)
                    if d is None:
                        continue
                    tsd, stt = frame_stats(run, row, traces, sel, groups, radius)
                    # align detection frames with the Chamfer frames by timestamp
                    idx = np.concatenate([np.searchsorted(d[t][0], tsd[t]) for t in traces])
                    ch = np.concatenate([d[t][1] for t in traces])[idx]
                    got[lab] = (tsd, ch, stt)
                labs = list(got)
                for i in range(len(labs)):
                    for k in range(i + 1, len(labs)):
                        a, b = got[labs[i]], got[labs[k]]
                        bid, nb = blocks(a[0])
                        W = resample_weights(nb)
                        dch = boot_means(np.stack([a[1] - b[1]]), bid, W)[:, 0]
                        cells, sign = [], {"ch": np.sign(np.mean(a[1] - b[1])) if ci(dch)[0] > 0 or ci(dch)[1] < 0 else 0}
                        for g in groups:
                            def rp(stt):
                                s3 = np.stack([np.bincount(bid, v, nb) for v in stt[g]])     # [3, B]: tp, n_pred, n_teacher
                                x = W @ s3.T
                                return (x[:, 0] / np.maximum(x[:, 2], 1)) * (x[:, 0] / np.maximum(x[:, 1], 1))
                            dd = rp(a[2]) - rp(b[2])
                            lo, hi = ci(dd)
                            cells.append(f"{np.mean(dd):+.3f} [{lo:+.3f}, {hi:+.3f}]")
                            sign[g] = np.sign(np.mean(dd)) if lo > 0 or hi < 0 else 0
                        lo, hi = ci(dch)
                        opp = sign["ch"] != 0 and any(sign[g] != 0 and sign[g] == sign["ch"] for g in groups)   # worse Chamfer, better detection
                        n_opp += opp
                        out.append(f"| {fold} | {s} | {row} | {labs[i]} − {labs[k]} | {np.mean(a[1] - b[1]):+.3f} [{lo:+.3f}, {hi:+.3f}] | {cells[0]} | {cells[1]} | {'**yes**' if opp else ''} |")
    summary["ranking_opposite_pairs"] = n_opp
    out.append(f"\n**Pairs resolved in opposite directions by Chamfer and detection: {n_opp}.**\n")


def report(out_dir: Path) -> None:
    out = ["# Protocol v3 — development folds (fifth, shadyside.central, ptbreeze), seeds 0 / 1\n",
           "R = GRT prob ≥ 3/255 (the R1 anchor's operating point), C = trained camera, L = u_* LiDAR; RALF (R+C) = RALF's C+R mode, "
           "RALF / RAA (R+C+L) = C+L+R mode. Chamfer (m) / F@0.5 m, frames pooled over the fold's test traces.\n"]
    summary = {}
    tier_tables(out)
    claims(out, summary)
    detection(out, summary)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "protocol_v3_report.md").write_text("\n".join(out) + "\n")
    json.dump(summary, open(out_dir / "protocol_v3_report.json", "w"), indent=1, default=float)
    print("\n".join(out[:40]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["singles", "report"])
    ap.add_argument("--out", type=Path, default=DATA / "results/sweep", help="report: output directory")
    a = ap.parse_args()
    singles() if a.stage == "singles" else report(a.out)
