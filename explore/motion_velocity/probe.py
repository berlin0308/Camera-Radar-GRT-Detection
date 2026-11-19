"""explore/motion-velocity, EXPLORATORY: linear (logistic) probes, moving vs stopped (motion-v5, world frame), from what a detector sees at the box.
Reads extract.py's boxes.json + tokens.npy; CPU only. One probe per class group (VRU, vehicle), pooled over the three dev folds.

Splits (neighbouring frames never straddle train and test):
  cv    grouped 5-fold CV, group = 60 s chunk of a trace (chunks assigned to folds at random, seed 0); out-of-fold scores pooled
  lofo  leave-one-dev-fold-out (train on two locations, test on the third)
L2 strength chosen by an inner grouped 3-fold CV on the training part only. Classes balanced by weight. Features standardised on the training part.
Interval: 95 % percentile bootstrap over 10 s blocks of the test items (2,000 draws), paired across feature sets.
Controls: the token probe refit with the training labels shuffled inside each training split; tokens away from the box (3 or 10 azimuth patches, or 2 range patches; scene context, the 3-patch one may hold azimuth sidelobes).

  OMP_NUM_THREADS=8 nice -n 19 python explore/motion_velocity/probe.py --data $IQ1M_DATA/explore/motion-velocity --out docs/explore/motion-velocity-assets
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

torch.set_num_threads(8)
SCAL = {
    "base": ["range", "abs_az", "log_n_cfar", "pow_max", "pow_sum"],
    "ego": ["ego_v"],
    "occ": ["occ_max", "occ_mean", "occ_frac"],
    "dop_raw": ["d_raw_med", "d_raw_absmed", "d_raw_std", "has_cfar"],
    "dop": ["res_absmed", "res_absmax", "res_frac", "res_wabs", "has_cfar"],
}
SETS = {                                        # name -> (scalar groups, use tokens)
    "range+power": (["base"], False),
    "range+power+ego": (["base", "ego"], False),
    "GRT occupancy": (["occ"], False),
    "CFAR Doppler, raw": (["dop_raw"], False),
    "CFAR Doppler, ego-compensated": (["dop"], False),
    "range+power+ego+Doppler": (["base", "ego", "dop"], False),
    "GRT token": ([], True),
    "GRT token, 3 patches away": ([], "off"),
    "GRT token, 2 range patches away": ([], "off_r"),
    "GRT token, 10 azimuth patches away": ([], "off_a10"),
    "GRT token + Doppler": (["dop"], True),
    "GRT token, shuffled labels": ([], True),
}
LAMS = (1e-4, 1e-3, 1e-2, 1e-1)
B = 2000


def auc(y, s):
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fit(X, y, lam):
    X, y = torch.from_numpy(X).double(), torch.from_numpy(y.astype(np.float64))
    w1 = 0.5 / max(y.mean().item(), 1e-6)
    w0 = 0.5 / max(1 - y.mean().item(), 1e-6)
    sw = torch.where(y > 0, torch.tensor(w1, dtype=torch.float64), torch.tensor(w0, dtype=torch.float64))
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ w + b
        loss = (sw * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).mean() + lam * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), b.detach().numpy()


def train_predict(Xtr, ytr, gtr, Xte, rng):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ug = np.unique(gtr)
    inner = rng.permutation(len(ug)) % 3
    gi = dict(zip(ug, inner))
    fi = np.array([gi[g] for g in gtr])
    best, bl = -1, LAMS[0]
    for lam in LAMS:
        s = np.full(len(ytr), np.nan)
        for k in range(3):
            tr, te = fi != k, fi == k
            if len(np.unique(ytr[tr])) < 2:
                continue
            w, b = fit(Xtr[tr], ytr[tr], lam)
            s[te] = Xtr[te] @ w + b
        a = auc(ytr[np.isfinite(s)], s[np.isfinite(s)])
        if a > best:
            best, bl = a, lam
    w, b = fit(Xtr, ytr, bl)
    return Xte @ w + b, bl


def design(R, tok, tok_off, name):
    groups, use_tok = SETS[name]
    cols = [c for g in groups for c in SCAL[g]]
    X = np.stack([R[c] for c in cols], 1) if cols else np.zeros((len(R["range"]), 0))
    if use_tok:
        X = np.concatenate([(tok if use_tok is True else tok_off[use_tok]).astype(np.float64), X], 1)
    return X


def boot_idx(blocks, rng):
    ub, inv = np.unique(blocks, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(ub))]
    for _ in range(B):
        pick = rng.integers(0, len(ub), len(ub))
        yield np.concatenate([members[i] for i in pick])


def summarize(y, scores: dict, blocks, mask, rng):
    """{set: [auc, lo, hi]} on the items in mask, plus paired differences."""
    idx = np.flatnonzero(mask)
    yy, bb = y[idx], blocks[idx]
    out = {k: [auc(yy, s[idx])] for k, s in scores.items()}
    draws = {k: [] for k in scores}
    for j in boot_idx(bb, rng):
        for k, s in scores.items():
            draws[k].append(auc(yy[j], s[idx][j]))
    for k in scores:
        d = np.array(draws[k])
        out[k] += list(np.nanpercentile(d, [2.5, 97.5]))
    pairs = {}
    for a_, b_ in [("GRT token", "range+power+ego"), ("CFAR Doppler, ego-compensated", "range+power+ego"), ("GRT token", "CFAR Doppler, ego-compensated"),
                   ("GRT token + Doppler", "GRT token"), ("range+power+ego+Doppler", "range+power+ego"), ("GRT occupancy", "range+power+ego"),
                   ("CFAR Doppler, ego-compensated", "CFAR Doppler, raw"), ("GRT token", "GRT token, 3 patches away"), ("GRT token", "GRT token, 2 range patches away"),
                   ("GRT token", "GRT token, 10 azimuth patches away")]:
        if a_ in scores and b_ in scores:
            d = np.array(draws[a_]) - np.array(draws[b_])
            pairs[f"{a_} - {b_}"] = [out[a_][0] - out[b_][0], *np.nanpercentile(d, [2.5, 97.5])]
    n1 = int(yy.sum())
    return {"auc": out, "pairs": pairs, "n_moving": n1, "n_stopped": int(len(yy) - n1), "blocks": int(len(np.unique(bb))),
            "blocks_stopped": int(len(np.unique(bb[~yy.astype(bool)])))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reading", default="v5", choices=("v5", "auto", "veh3"), help="v5 = motion-v5 labels; auto = Amendment A labels only; veh3 = v5, vehicles count as moving only at track speed >= 3 m/s")
    a = ap.parse_args()
    D, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = json.load(open(D / "boxes.json"))
    tok_all = np.load(D / "tokens.npy")
    off_all = {k: np.load(D / f) for k, f in (("off", "tokens_off.npy"), ("off_r", "tokens_off_r.npy"), ("off_a10", "tokens_off_a10.npy"))}
    assert len(tok_all) == len(recs)
    if a.reading == "auto":
        keep = np.array([r["auto"] in ("moving", "stopped") for r in recs])
    elif a.reading == "veh3":
        keep = np.array([not (r["group"] == "vehicle" and r["motion"] == "moving" and not (r["speed_auto"] or 0) >= 3.0) for r in recs])
    else:
        keep = np.ones(len(recs), bool)
    res = {"reading": a.reading}
    for grp in ("vru", "vehicle"):
        m = keep & np.array([r["group"] == grp for r in recs])
        Rl = [recs[i] for i in np.flatnonzero(m)]
        tok, tok_off = tok_all[m], {k: v[m] for k, v in off_all.items()}
        lab = "auto" if a.reading == "auto" else "motion"
        y = np.array([r[lab] == "moving" for r in Rl], np.int64)
        R = {c: np.array([float(r[c]) for r in Rl]) for c in ("range", "occ_max", "occ_mean", "occ_frac", "pow_max", "pow_sum", "d_raw_med", "d_raw_absmed",
                                                                "d_raw_std", "has_cfar", "res_absmed", "res_absmax", "res_frac", "res_wabs", "ego_v", "t")}
        R["abs_az"] = np.abs([r["az"] for r in Rl])
        R["log_n_cfar"] = np.log1p([r["n_cfar"] for r in Rl])
        trace = np.array([r["trace"] for r in Rl])
        fold = np.array([r["fold"] for r in Rl])
        chunk = np.array([f"{t}|{int(x // 60)}" for t, x in zip(trace, R["t"])])
        block = np.array([f"{t}|{int(x // 10)}" for t, x in zip(trace, R["t"])])
        rng = np.random.default_rng(0)
        uc = np.unique(chunk)
        cvk = dict(zip(uc, rng.permutation(len(uc)) % 5))
        cvf = np.array([cvk[c] for c in chunk])
        G = {"n": int(len(y)), "n_moving": int(y.sum()), "n_stopped": int(len(y) - y.sum())}
        for split in ("cv", "lofo"):
            parts = [(cvf != k, cvf == k) for k in range(5)] if split == "cv" else [(fold != f, fold == f) for f in ("fifth", "central", "ptbreeze")]
            scores, lam = {}, {}
            for name in SETS:
                X = design(R, tok, tok_off, name)
                s = np.full(len(y), np.nan)
                lam[name] = []
                for tr, te in parts:
                    ytr = y[tr].copy()
                    if name.endswith("shuffled labels"):
                        ytr = np.random.default_rng(1).permutation(ytr)
                    s[te], l_ = train_predict(X[tr], ytr, chunk[tr], X[te], np.random.default_rng(2))
                    lam[name].append(l_)
                scores[name] = s
                print(grp, split, name, "AUC", round(auc(y, s), 3), "lam", lam[name], flush=True)
            S = {"lam": lam}
            masks = {"all": np.ones(len(y), bool), "fifth": fold == "fifth", "central": fold == "central", "ptbreeze": fold == "ptbreeze",
                     "near <10 m": R["range"] < 10, "far 10-22 m": R["range"] >= 10,
                     "ego < 0.3 m/s": R["ego_v"] < 0.3, "ego 0.3-1.2 m/s": (R["ego_v"] >= 0.3) & (R["ego_v"] < 1.2), "ego >= 1.2 m/s": R["ego_v"] >= 1.2}
            for mk, mm in masks.items():
                if mm.sum() and 0 < y[mm].sum() < mm.sum():
                    S[mk] = summarize(y, scores, block, mm, np.random.default_rng(3))
            G[split] = S
            np.save(D / f"scores_{a.reading}_{grp}_{split}.npy", np.stack([scores[k] for k in SETS]))  # outside the repo
        res[grp] = G
    (out / f"probe_{a.reading}.json").write_text(json.dumps(res, indent=1, default=float))
    print("done", flush=True)


if __name__ == "__main__":
    main()
