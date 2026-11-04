"""Integrity of the finished store: every expected output exists, every logit-derived R1 record against the stored scores on the same rows, manifest sizes and a hash sample. Writes reports/tier2_check.md; exits non-zero on a problem.

  python -m scoreboard.check
"""
import random
import sys

import numpy as np

from scoreboard import store
from scoreboard.defs import DATA, FOLDS, ROOT, SCEN, SEEDS, input_key, old_metrics_name, stored_columns
from scoreboard.load import manifest, record_path
from scoreboard.metrics import COL

MAX_MEAN_M, MAX_MEAN_F = 0.01, 0.01


def main() -> None:
    bad, n, dc, df, worst = [], 0, [], [], (0, "")
    missing = {"logits": 0, "records r1": 0, "records fmax": 0, "curves": 0, "swap": 0, "attribution": 0, "gates": 0}
    for fold, traces in FOLDS.items():
        for (m, mode), rows in stored_columns().items():
            col = f"{m}_{mode}"
            for seed in SEEDS:
                seen = {}
                for row in rows:
                    seen.setdefault(input_key(row, mode), row)
                for key, row in seen.items():
                    for t in traces:
                        name = t.replace("/", "_")
                        if not (ROOT / "logits/test" / fold / f"s{seed}" / col / key / name / "meta.json").exists():
                            missing["logits"] += 1
                            bad.append(f"logits missing: {fold} s{seed} {col} {key} {t}")
                        if not (ROOT / "curves/test" / fold / f"s{seed}" / col / f"{key}__{name}.npz").exists():
                            missing["curves"] += 1
                            bad.append(f"curve missing: {fold} s{seed} {col} {key} {t}")
                        if not (ROOT / "records/test" / fold / f"s{seed}" / f"{col}__swap" / f"{key}__{name}.npz").exists():
                            missing["swap"] += 1
                            bad.append(f"swap missing: {fold} s{seed} {col} {key} {t}")
                        if m == "ralf" and not (ROOT / "gates" / fold / f"s{seed}" / mode / f"{key}__{name}.npz").exists():
                            missing["gates"] += 1
                            bad.append(f"gate map missing: {fold} s{seed} {mode} {key} {t}")
                        if col in ("raa_rc_CR", "raa_rcl_CLR", "ralf_CR", "ralf_CLR") and not (ROOT / "attribution" / fold / f"s{seed}" / col / f"{key}__{name}.npz").exists():
                            missing["attribution"] += 1
                            bad.append(f"attribution missing: {fold} s{seed} {col} {key} {t}")
                        for op in ("r1", "fmax"):
                            p = record_path(m, mode, row, fold, seed, t, "test", op)
                            if not p.exists():
                                missing[f"records {op}"] += 1
                                bad.append(f"record missing: {p}")
                                continue
                            if op != "r1":
                                continue
                            z = np.load(p)
                            o = np.load(DATA / "results/chamfer" / old_metrics_name(m, mode, row, fold, seed) / t / "metrics.npz")
                            if not np.array_equal(z["ts"], o["ts"][z["row"]]):
                                bad.append(f"timestamps differ: {p}")
                            a, b = z["rec"][:, COL["chamfer_m"]], o["chamfer_m"][z["row"]]
                            c, d = z["rec"][:, COL["f05"]], o["f05"][z["row"]]
                            x, y = abs(float(a.mean() - b.mean())), abs(float(c.mean() - d.mean()))
                            dc.append(x), df.append(y)
                            n += 1
                            if x > worst[0]:
                                worst = (x, f"{fold} s{seed} {col} {key} {t}")
                            if x > MAX_MEAN_M or y > MAX_MEAN_F:
                                bad.append(f"differs from stored: {fold} s{seed} {col} {key} {t}: Chamfer {x:.4f}, F {y:.4f}")
    grt = sum((ROOT / "logits/test" / f / "grt" / f"r-{rv}" / t.replace("/", "_") / "meta.json").exists() for f, ts in FOLDS.items() for t in ts for rv in {s["radar"] for s in SCEN.values()})
    if grt != 68:
        bad.append(f"grt shards {grt} of 68")
    lines = manifest()
    gone, wrong = 0, 0
    for m in lines:
        p = ROOT / m["path"]
        if not p.exists():
            gone += 1
            bad.append(f"manifest path missing: {m['path']}")
        elif p.is_file() and p.stat().st_size != m["bytes"]:
            wrong += 1
            bad.append(f"manifest size differs: {m['path']}")
    random.seed(0)
    logit_lines = [m for m in lines if m["kind"] == "logits"]
    sample = random.sample(logit_lines, min(25, len(logit_lines)))
    import hashlib
    hash_bad = 0
    for m in sample:
        if hashlib.sha256((ROOT / m["path"]).read_bytes()).hexdigest() != m["sha256"]:
            hash_bad += 1
            bad.append(f"hash differs: {m['path']}")
    leak = [m["path"] for m in lines if any(x in m["path"] for x in ("edgewood", "shadyside.west"))]
    if leak:
        bad.append(f"final-trace paths in the store: {leak[:5]}")
    dirty = sum("+dirty" in str(m.get("commit")) for m in lines)
    text = (f"# Tier 2 check\n\nLogit-derived records at R1 against stored `metrics.npz` on the same rows: {n} shards, mean Chamfer |difference| median {np.median(dc):.5f}, p95 {np.percentile(dc, 95):.5f}, "
            f"max {max(dc):.5f} m ({worst[1]}); mean F@0.5 |difference| max {max(df):.5f}. Bars: 0.01.\n\nMissing outputs: {missing}. GRT logit shards {grt} of 68.\n\nManifest: {len(lines)} current lines; {gone} paths missing, {wrong} sizes differ; "
            f"{len(sample)} logit shards hashed, {hash_bad} differ. Final-trace paths: {len(leak)}. Lines written from a dirty tree: {dirty}.\n\nProblems: {len(bad)}.\n\n" + "\n".join(f"- {b}" for b in bad[:60]) + "\n")
    store.save_text(ROOT / "reports" / "tier2_check.md", "report", text)
    print(text, flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
