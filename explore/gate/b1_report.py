"""B1 scoring and report (design section 9): C+R-GRT+B1 against C+R-GRT and C+R-CFAR on the three development folds, from the stored Track A records and B1's gated-frame records.

Needs SCOREBOARD_PROFILE=v31, SCOREBOARD_ROOT = the formal v4 store (read only; for the Track A columns and the paired bootstrap), IQ1M_DATA = the stride-4 root. The B1 records
(<OUT>/b1/v4/records, from `sbev.score records` on the B1 store) and the gate files are read from <OUT>/b1. CPU only.

  python -m explore.gate.b1_report            # writes docs/results/explore-b1-gated-normaliser.md and <OUT>/b1/summary.json
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.gate.paths import FOLD_TRACES, OUT  # noqa: E402
from sbev.common import CONDITIONS, FAILURE_ROWS, ROWS21  # noqa: E402
from sbev.report import ce_table, load_folds, mce_boot  # noqa: E402
from sbev.report_conditions import diff_draws, excludes_zero, fmt_diff  # noqa: E402
from scoreboard.metrics import COLUMNS as MCOLS  # noqa: E402
from sbev.data import row_spec, shard_key  # noqa: E402

B1 = OUT / "b1"
FOLDS = ["fifth", "central", "ptbreeze"]
ROWS = list(ROWS21) + list(FAILURE_ROWS)
CD, F05 = MCOLS.index("chamfer_m"), MCOLS.index("f05")
G, C = "sbev_grt", "sbev_cfar"


def gate_mask(variant: str, trace: str, tau: float) -> np.ndarray:
    z = np.load(B1 / "gate" / variant / (trace.replace("/", "_") + ".npz"))
    return z["rows"], z["g_near"] > tau


def add_b1(F, fold: str, tau: float, root: Path) -> dict:
    """Adds column 'b1' to the fold: Track A's C+R-GRT records with the gated frames replaced by the B1 forward's. Returns {row: gated share}."""
    share = {}
    for r in ROWS:
        g = F.data[(G, r)]
        cd, f = g["cd"].astype(np.float64).copy(), g["f"].astype(np.float64).copy()
        spec = row_spec(r)
        n_g = n = 0
        off = 0
        for t, ts in zip(FOLD_TRACES[fold], g["ts"]):
            m = len(ts)
            if spec["keep_rad"] != 0:
                v = spec["radar"]
                rows, mask = gate_mask(v, t, tau)
                assert np.array_equal(rows, g["rows"][off:off + m]), (fold, r, t)
                if mask.any():
                    z = np.load(root / "records/test" / fold / "s0" / "sbev_grt_CR__cdmin" / f"{shard_key(spec, 'grt')}__{t.replace('/', '_')}.npz")
                    gr = np.load(B1 / "v4/cache/radar_bev" / v / t / "gated_rows.npy") if v != "clean" else np.load(B1 / "data/cache/radar_bev/clean" / t / "gated_rows.npy")
                    assert np.array_equal(z["row"], gr) and np.array_equal(rows[mask], gr), (fold, r, t, "gated rows differ")
                    pos = off + np.flatnonzero(mask)
                    cd[pos], f[pos] = z["rec"][:, CD], z["rec"][:, F05]
                n_g += int(mask.sum())
            n += m
            off += m
        share[r] = n_g / n
        F.data[("b1", r)] = {"cd": cd.astype(np.float32), "f": f.astype(np.float32), "ts": g["ts"], "rows": g["rows"]}
        F.mean[("b1", r)] = (float(cd.mean()), float(f.mean()))
    F.cols["b1"] = 0
    return share


def extra_selector(Fs: dict, share: dict) -> tuple:
    """Post-hoc, not in the B1 spec: A's leave-one-fold-out selector bits (S-ii, S-iii: GRT or CFAR per frame) with C+R-GRT+B1 as the GRT arm. Returns (markdown lines, numbers)."""
    z = np.load(OUT / "decisions_lofo.npz")
    sets = {"weather (20 rows)": [r for r in ROWS if r not in ("clean", "camera_absent", "radar_absent")], "all 23 rows": list(ROWS)}
    names = ["G", "b1", "C", "selG2", "selB2", "selG3", "selB3", "OfG", "OfB"]
    dr, mn = {}, {}
    for f in FOLDS:
        F = Fs[f]
        vecs, labels = [], []
        for r in ROWS:
            g, b, c = (F.data[(k, r)]["cd"].astype(np.float64) for k in (G, "b1", C))
            b2, b3 = z[f"{f}/{r}/S-ii"].astype(bool), z[f"{f}/{r}/S-iii"].astype(bool)
            for n, v in (("G", g), ("b1", b), ("C", c), ("selG2", np.where(b2, g, c)), ("selB2", np.where(b2, b, c)), ("selG3", np.where(b3, g, c)), ("selB3", np.where(b3, b, c)),
                         ("OfG", np.minimum(g, c)), ("OfB", np.minimum(b, c))):
                vecs.append(v)
                labels.append((r, n))
        d = F.boot(vecs)
        dr[f] = {l: d[:, i] for i, l in enumerate(labels)}
        mn[f] = {l: float(v.mean()) for l, v in zip(labels, vecs)}
    L, nums = [], {}
    for sname, rows in sets.items():
        def get(f, n):
            return float(np.mean([mn[f][(r, n)] for r in rows])), np.mean([dr[f][(r, n)] for r in rows], axis=0)
        def orow(f, a, b):
            return float(np.mean([min(mn[f][(r, a)], mn[f][(r, b)]) for r in rows])), np.mean([np.minimum(dr[f][(r, a)], dr[f][(r, b)]) for r in rows], axis=0)
        L += [f"**{sname}** (mean Chamfer, m; best fixed = the better of the two arms in hindsight)\n", "| | " + " | ".join(FOLDS + ["mean over the folds"]) + " |", "|---|" + "---:|" * (len(FOLDS) + 1)]
        rowsdef = [("C+R-GRT", lambda f: get(f, "G")), ("C+R-GRT+B1", lambda f: get(f, "b1")), ("C+R-CFAR", lambda f: get(f, "C")),
                   ("best fixed of (C+R-GRT, C+R-CFAR)", lambda f: min(get(f, "G"), get(f, "C"), key=lambda t: t[0])), ("best fixed of (B1, C+R-CFAR)", lambda f: min(get(f, "b1"), get(f, "C"), key=lambda t: t[0])),
                   ("A's S-ii, GRT arm = C+R-GRT", lambda f: get(f, "selG2")), ("A's S-ii, GRT arm = B1", lambda f: get(f, "selB2")),
                   ("A's S-iii, GRT arm = C+R-GRT", lambda f: get(f, "selG3")), ("A's S-iii, GRT arm = B1", lambda f: get(f, "selB3")),
                   ("per-row oracle (C+R-GRT, C+R-CFAR)", lambda f: orow(f, "G", "C")), ("per-row oracle (B1, C+R-CFAR)", lambda f: orow(f, "b1", "C")),
                   ("per-frame oracle (C+R-GRT, C+R-CFAR)", lambda f: get(f, "OfG")), ("per-frame oracle (B1, C+R-CFAR)", lambda f: get(f, "OfB"))]
        for lab, fn in rowsdef:
            vals = [fn(f) for f in FOLDS]
            vals.append((float(np.mean([v[0] for v in vals])), np.mean([v[1] for v in vals], axis=0)))
            L.append(f"| {lab} | " + " | ".join(f"{v[0]:.3f}" for v in vals) + " |")
            nums.setdefault(sname, {})[lab] = [v[0] for v in vals]
        for lab, a, b in (("S-ii with B1 arm minus S-ii with C+R-GRT arm", "selB2", "selG2"), ("S-iii with B1 arm minus S-iii with C+R-GRT arm", "selB3", "selG3"),
                          ("S-iii with B1 arm minus the better of (B1, C+R-CFAR)", "selB3", None)):
            cells = []
            for f in FOLDS + ["mean"]:
                fl = FOLDS if f == "mean" else [f]
                dd = []
                for ff in fl:
                    sa = get(ff, a)
                    sb = get(ff, b) if b else min(get(ff, "b1"), get(ff, "C"), key=lambda t: t[0])
                    dd.append((sa[0] - sb[0], sa[1] - sb[1]))
                m, dv = float(np.mean([x[0] for x in dd])), np.mean([x[1] for x in dd], axis=0)
                lo, hi = np.percentile(dv, [2.5, 97.5])
                cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("*" if lo > 0 or hi < 0 else ""))
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
    return L, nums


def main() -> None:
    tau = json.load(open(B1 / "gate.json"))["tau_db"]
    root = B1 / "v4"
    _, folds, Fs = load_folds()
    assert folds == FOLDS
    share = {f: add_b1(Fs[f], f, tau, root) for f in FOLDS}
    out = {"tau_db": tau, "gated_share": share}
    per = {f: {k: diff_draws(Fs[f], "b1", ref, key) for k, ref in (("G", G), ("C", C)) for key in ("cd", "f")} for f in FOLDS} if False else None
    d = {}
    for f in FOLDS:
        for ref, name in ((G, "G"), (C, "C")):
            for key in ("cd", "f"):
                d[(f, name, key)] = diff_draws(Fs[f], "b1", ref, key)
    L = []
    w = L.append
    ids = {"G": "C+R-GRT", "C": "C+R-CFAR"}
    # ---- per fold tables
    for f in FOLDS:
        F = Fs[f]
        w(f"### Fold {f}\n")
        w("| row | gated frames | C+R-GRT | C+R-GRT+B1 | C+R-CFAR | B1 - C+R-GRT | B1 - C+R-CFAR | F@0.5: B1 - C+R-GRT | F@0.5: B1 - C+R-CFAR |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in ROWS:
            w(f"| {r} | {100 * share[f][r]:.0f}% | {F.cd(G, r):.3f} | {F.cd('b1', r):.3f} | {F.cd(C, r):.3f} | {fmt_diff(d[(f, 'G', 'cd')][0][r], d[(f, 'G', 'cd')][1][r])} | "
              f"{fmt_diff(d[(f, 'C', 'cd')][0][r], d[(f, 'C', 'cd')][1][r])} | {fmt_diff(d[(f, 'G', 'f')][0][r], d[(f, 'G', 'f')][1][r])} | {fmt_diff(d[(f, 'C', 'f')][0][r], d[(f, 'C', 'f')][1][r])} |")
        w("")
    # ---- mean over the folds
    w("### Mean over the three folds (mean of the three fold differences; CI from the folds' mean draws)\n")
    w("| row | C+R-GRT | C+R-GRT+B1 | C+R-CFAR | B1 - C+R-GRT | B1 - C+R-CFAR | F@0.5: B1 - C+R-GRT | F@0.5: B1 - C+R-CFAR |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    mean = {}
    for r in ROWS:
        cells = []
        for name in ("G", "C"):
            for key in ("cd", "f"):
                m = float(np.mean([d[(f, name, key)][0][r] for f in FOLDS]))
                dr = np.mean([d[(f, name, key)][1][r] for f in FOLDS], axis=0)
                mean[(r, name, key)] = (m, dr)
        cells = [fmt_diff(*mean[(r, 'G', 'cd')]), fmt_diff(*mean[(r, 'C', 'cd')]), fmt_diff(*mean[(r, 'G', 'f')]), fmt_diff(*mean[(r, 'C', 'f')])]
        w(f"| {r} | {np.mean([Fs[f].cd(G, r) for f in FOLDS]):.3f} | {np.mean([Fs[f].cd('b1', r) for f in FOLDS]):.3f} | {np.mean([Fs[f].cd(C, r) for f in FOLDS]):.3f} | " + " | ".join(cells) + " |")
    w("")
    # ---- mCE, worst row
    w("### mCE against C+R-CFAR (reference = 1), worst row, per fold\n")
    w("| fold | mCE C+R-GRT | mCE C+R-GRT+B1 [95% CI] | worst row C+R-GRT (m) | worst row B1 (m) | B1 - C+R-GRT worst-row difference [CI] |")
    w("|---|---:|---:|---|---|---|")
    mce_rows = {}
    for f in FOLDS:
        F = Fs[f]
        tg, tb = ce_table(F, G), ce_table(F, "b1")
        mce_d, dw = mce_boot(F, "b1")
        mce_g, dwg = mce_boot(F, G)
        lo, hi = np.percentile(mce_d, [2.5, 97.5])
        dd = dw - dwg
        wl, wh = np.percentile(dd, [2.5, 97.5])
        mce_rows[f] = {"mce_g": tg["mce"], "mce_b1": tb["mce"], "mce_b1_ci": [float(lo), float(hi)], "worst_g": [tg["worst"], tg["worst_row"]], "worst_b1": [tb["worst"], tb["worst_row"]]}
        w(f"| {f} | {tg['mce']:.3f} | {tb['mce']:.3f} [{lo:.3f}, {hi:.3f}] | {tg['worst']:.3f} ({tg['worst_row']}) | {tb['worst']:.3f} ({tb['worst_row']}) | {tb['worst'] - tg['worst']:+.3f} [{wl:+.3f}, {wh:+.3f}] |")
    w("")
    w("| fold | CE night: GRT / B1 | CE rain | CE snow | CE smoke | CE mud |")
    w("|---|---|---|---|---|---|")
    for f in FOLDS:
        tg, tb = ce_table(Fs[f], G), ce_table(Fs[f], "b1")
        w(f"| {f} | " + " | ".join(f"{tg['ce'][c]:.3f} / {tb['ce'][c]:.3f}" for c in CONDITIONS) + " |")
    w("")
    # ---- questions and kill
    s3 = {f: (d[(f, 'G', 'cd')][0]["rain_s3"], np.percentile(d[(f, 'G', 'cd')][1]["rain_s3"], [2.5, 97.5])) for f in FOLDS}
    repro = all(v[1][1] < 0 for v in s3.values())
    clean = {f: d[(f, 'G', 'cd')][0]["clean"] for f in FOLDS}
    clean_mean = float(np.mean(list(clean.values())))
    clean_draws = np.mean([d[(f, 'G', 'cd')][1]["clean"] for f in FOLDS], axis=0)
    cl_lo, cl_hi = np.percentile(clean_draws, [2.5, 97.5])
    kill = (not repro) or clean_mean > 0.02
    ahead = {f: {f"rain_s{l}": (d[(f, 'C', 'cd')][0][f"rain_s{l}"], tuple(np.percentile(d[(f, 'C', 'cd')][1][f"rain_s{l}"], [2.5, 97.5]))) for l in (1, 2, 3, 4)} for f in FOLDS}
    out.update({"s3_gain": {f: [v[0], *map(float, v[1])] for f, v in s3.items()}, "s3_reproduces": bool(repro), "clean_cost_mean": clean_mean, "clean_cost_ci": [float(cl_lo), float(cl_hi)],
                "clean_cost_by_fold": clean, "kill": bool(kill), "mce": mce_rows, "rain_vs_cfar": {f: {r: [v[0], *map(float, v[1])] for r, v in x.items()} for f, x in ahead.items()}})
    out["mean_diffs"] = {f"{r}|{n}|{k}": float(mean[(r, n, k)][0]) for r in ROWS for n in ("G", "C") for k in ("cd", "f")}
    xl, xn = extra_selector(Fs, share)
    out["extra_selector"] = xn
    (B1 / "report_extra.md").write_text("\n".join(xl) + "\n")
    out["gated_clean_night"] = {f: {r: share[f][r] for r in ("clean", "night_s1", "night_s4")} for f in FOLDS}
    (B1 / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    (B1 / "report_tables.md").write_text("\n".join(L) + "\n")
    print("B1 report tables written;", "kill" if kill else "kill condition not met", "| S3 gain reproduces on all folds:", repro, "| clean cost mean", f"{clean_mean:+.3f}")


if __name__ == "__main__":
    main()
