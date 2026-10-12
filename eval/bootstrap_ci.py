"""Paired block-bootstrap CIs of mean Chamfer from the per-frame metrics.npz files (P0.2, 10/07).

  python eval/bootstrap_ci.py --run avail_resid_g1 --ref avail_resid_v1
  python eval/bootstrap_ci.py --pair fusion_avail_resid_g1_clean_CR R_t_clean_fov56
Reads results/chamfer/<name>/<trace>/metrics.npz (chamfer_m, ts) for both sides, pairs frames by ts, resamples
contiguous 10 s blocks (frames are autocorrelated) with replacement, and reports the 95% percentile CI of each mean
and of the paired difference A - B. "resolved" = the CI of the difference excludes 0. With --run / --ref it scores the
rows the pass criteria hinge on: C+R vs radar alone (at its validation threshold, t_*), C+R and C+L+R vs --ref.
Writes results/sweep/ci_<run>_vs_<ref>.md (or ci_pairs.md).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iq1m_paths import DATA  # noqa: E402

ROWS = ["clean", "night_s3", "night_s4", "smoke_s2", "smoke_s3", "smoke_s4", "smokeplume_s4", "lsector_s4", "mud_s3"]


def load(name, trace):
    d = np.load(DATA / "results/chamfer" / name / trace / "metrics.npz")
    return d["chamfer_m"].astype(np.float64), d["ts"]


def paired_ci(a, ta, b, tb, block_s=10.0, n_boot=2000, seed=0):
    """Means of a, b and a - b with 95% CIs; frames paired by timestamp, blocks of block_s seconds."""
    ts, ia, ib = np.intersect1d(ta, tb, return_indices=True)
    assert len(ts) >= 0.99 * max(len(ta), len(tb)), f"only {len(ts)} of {len(ta)} / {len(tb)} frames pair up"
    a, b = a[ia], b[ib]
    blk = np.floor((ts - ts[0]) / block_s).astype(int)
    _, blk = np.unique(blk, return_inverse=True)
    nb = blk.max() + 1
    n = np.bincount(blk, minlength=nb)
    sa, sb = np.bincount(blk, a, nb), np.bincount(blk, b, nb)
    idx = np.random.default_rng(seed).integers(0, nb, (n_boot, nb))
    cnt = n[idx].sum(1)
    ma, mb = sa[idx].sum(1) / cnt, sb[idx].sum(1) / cnt
    ci = lambda x: np.percentile(x, [2.5, 97.5])  # noqa: E731
    return dict(n=len(ts), blocks=nb, a=a.mean(), b=b.mean(), d=a.mean() - b.mean(),
                ci_a=ci(ma), ci_b=ci(mb), ci_d=ci(ma - mb))


def selftest():
    rng = np.random.default_rng(1)
    t = np.arange(1000) * 0.2
    b = rng.gamma(2, 0.3, 1000)
    r = paired_ci(b + 0.1, t, b, t)
    assert abs(r["d"] - 0.1) < 1e-9 and np.allclose(r["ci_d"], 0.1) and r["blocks"] == 20
    r = paired_ci(b, t, b[::-1].copy(), t)
    assert r["ci_d"][0] < 0 < r["ci_d"][1]
    print("selftest ok")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run")
    p.add_argument("--ref")
    p.add_argument("--rows", nargs="+", default=ROWS)
    p.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"), help="two results/chamfer names")
    p.add_argument("--trace", default="outdoor/fifth")
    p.add_argument("--block-s", type=float, default=10.0)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--name", help="output file name stem (default ci_<run>_vs_<ref> / ci_pairs)")
    args = p.parse_args()
    if args.selftest:
        return selftest()
    pairs = [tuple(x) for x in args.pair or []]
    if args.run:
        for s in args.rows:
            rv = s if s.split("_")[0] in ("rain", "snow", "smoke", "mud") else "clean"  # night / plume / sector: clean radar
            pairs.append((f"fusion_{args.run}_{s}_CR", f"R_t_{rv}_fov56"))
            if args.ref:
                pairs += [(f"fusion_{args.run}_{s}_{m}", f"fusion_{args.ref}_{s}_{m}") for m in ("CR", "CLR")]
    out = [f"# Paired block-bootstrap 95% CIs ({args.block_s:g} s blocks, {args.n_boot} resamples, trace `{args.trace}`)\n",
           "| A | B | frames / blocks | mean A [CI] | mean B [CI] | A − B [CI] | resolved |", "|---|---|---|---|---|---|---|"]
    for a_name, b_name in pairs:
        try:
            r = paired_ci(*load(a_name, args.trace), *load(b_name, args.trace), args.block_s, args.n_boot)
        except FileNotFoundError as e:
            out.append(f"| `{a_name}` | `{b_name}` | missing: {Path(e.filename).parent.parent.name} | | | | |")
            continue
        f = lambda m, c: f"{m:.3f} [{c[0]:.3f}, {c[1]:.3f}]"  # noqa: E731
        res = "yes" if r["ci_d"][0] > 0 or r["ci_d"][1] < 0 else "**no**"
        out.append(f"| `{a_name}` | `{b_name}` | {r['n']} / {r['blocks']} | {f(r['a'], r['ci_a'])} | {f(r['b'], r['ci_b'])} | "
                   f"{r['d']:+.3f} [{r['ci_d'][0]:+.3f}, {r['ci_d'][1]:+.3f}] | {res} |")
    name = f"{args.name}.md" if args.name else (f"ci_{args.run}_vs_{args.ref or 'R'}.md" if args.run else "ci_pairs.md")
    path = DATA / "results/sweep" / name
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print("->", path)


if __name__ == "__main__":
    main()
