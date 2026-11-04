"""Pilot gate before any full forward pass (docs/designs/scoreboard-data.md "Pilot, then budget"). Compares every pilot shard with the stored per-frame
scores on the identical rows, writes real KB per map and GPU seconds, projects the full passes, and writes plan.json only if everything passes.
Exits non-zero otherwise.

  python -m scoreboard.pilot
"""
import json
import sys
from collections import defaultdict

import numpy as np

from scoreboard import store
from scoreboard.defs import DATA, FOLDS, FOVM, RES, ROOT, SCEN, SEEDS, TEST_STRIDE, dev_only, input_key, old_metrics_name, r1_threshold, stored_columns, threshold_level, to_full, unpack
from scoreboard.metrics import COL, frame_record
from scoreboard.store import LogitReader

BASE = ROOT / "pilot" / "logits" / "test"
MAX_MEAN_DIFF_M = 0.01     # the Research page's validity gate
LADDER = ["ralf_R", "raa_rc_R:s1", "stride4:s1"]
PROJECT_LIMIT_GB = 450.0
GT = {}


def gt_frame(t, r):
    if t not in GT:
        GT[t] = np.load(DATA / "cache/lidar_bev/clean" / t / "occ.npy", mmap_mode="r")
    return unpack(GT[t][r]) & FOVM[:, None]


def main() -> None:
    problems, lines = [], ["# Scoreboard pilot\n", "Every (method, mode, key, trace) on every 80th GT row, against stored `metrics.npz` on the same rows at the stored R1. Bar: mean Chamfer within 0.01 m.\n"]
    sizes = defaultdict(list)
    table = ["| fold | seed | method | mode | key | trace | frames | mean Chamfer mine / stored (m) | max frame |Δ| (m) | mean F@0.5 mine / stored | KB/map |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for fold, traces in FOLDS.items():
        for (method, mode), rows in stored_columns().items():
            for seed in SEEDS:
                thr = r1_threshold(method, fold, seed)
                lv = threshold_level(thr)
                seen = {}
                for row in rows:
                    seen.setdefault(input_key(row, mode), row)
                for key, row in seen.items():
                    for t in dev_only(traces):
                        f = BASE / fold / f"s{seed}" / f"{method}_{mode}" / key / t.replace("/", "_")
                        if not store.logit_done(f):
                            problems.append(f"missing {f}")
                            continue
                        r = LogitReader(f)
                        z = np.load(DATA / "results/chamfer" / old_metrics_name(method, mode, row, fold, seed) / t / "metrics.npz")
                        if not np.array_equal(r.ts, z["ts"][r.rows]):
                            problems.append(f"timestamps differ: {f}")
                        ch, ff = [], []
                        for i, rw in enumerate(r.rows):
                            rec = frame_record(to_full(r.frame(i) >= lv), gt_frame(t, int(rw)))
                            ch.append(rec[COL["chamfer_m"]]), ff.append(rec[COL["f05"]])
                        ch, ff = np.array(ch), np.array(ff)
                        old, oldf = z["chamfer_m"][r.rows], z["f05"][r.rows]
                        d = abs(ch.mean() - old.mean())
                        kb = r.index[-1] / len(r) / 1e3
                        sizes[f"{method}_{mode}"].append(kb)
                        r.close()
                        table.append(f"| {fold} | {seed} | {method} | {mode} | {key} | {t} | {len(ch)} | {ch.mean():.4f} / {old.mean():.4f} | {np.abs(ch - old).max():.3f} | {ff.mean():.4f} / {oldf.mean():.4f} | {kb:.0f} |")
                        if d > MAX_MEAN_DIFF_M:
                            problems.append(f"{fold} s{seed} {method} {mode} {key} {t}: mean Chamfer differs by {d:.4f} m")
        # GRT logits vs prob.npy
        for rv in sorted({s["radar"] for s in SCEN.values()}):
            for t in traces:
                f = BASE / fold / "grt" / f"r-{rv}" / t.replace("/", "_")
                if not store.logit_done(f):
                    problems.append(f"missing {f}")
                    continue
                r = LogitReader(f)
                p = np.load(DATA / "cache/radar_bev" / rv / t / "prob.npy", mmap_mode="r")
                sizes["grt"].append(r.index[-1] / len(r) / 1e3)
                # uint8(sigmoid * 255) >= 3 has logit >= -4.431; levels 56 and above are certainly above it, level 54 and below certainly not
                bad, tot = 0, 0
                for i, rw in enumerate(r.rows):
                    lv_ = r.frame(i)
                    a = np.asarray(p[int(rw)])[FOVM] >= 3
                    sure = (lv_ >= 56) | (lv_ <= 54)
                    bad += int(((lv_ >= 56) != a)[sure].sum())
                    tot += int(sure.sum())
                frac = bad / max(tot, 1)
                table.append(f"| {fold} | | grt | | r-{rv} | {t} | {len(r)} | cells disagreeing with prob.npy >= 3: {frac:.2e} | | | {sizes['grt'][-1]:.0f} |")
                if frac > 1e-3:
                    problems.append(f"{fold} grt {rv} {t}: {frac:.2e} of cells disagree with prob.npy")
                r.close()
    frames = sum(len(np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy", mmap_mode="r")) for ts in FOLDS.values() for t in ts)
    per_fold = {fold: sum(len(np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy", mmap_mode="r")) for t in ts) for fold, ts in FOLDS.items()}
    # projection: per column, number of (key, fold, seed) sets x frames x real KB
    def project(stride, skip, seed1_stride=None):
        gb = 0.0
        for (m, mo), rows in stored_columns().items():
            col = f"{m}_{mo}"
            keys = len({input_key(r, mo) for r in rows})
            for seed in SEEDS:
                if col in skip or f"{col}:s{seed}" in skip:
                    continue
                st = seed1_stride if (seed1_stride and seed == 1) else stride
                gb += sum(keys * n / st * np.mean(sizes[col]) for n in per_fold.values()) / 1e6
        gb += 17 * sum(per_fold.values()) / stride * np.mean(sizes["grt"]) / 1e6
        return gb
    skip, stride2 = [], None
    proj = project(TEST_STRIDE, skip)
    decisions = [f"every {TEST_STRIDE}nd GT row, all columns: projected {proj:.0f} GB of logits"]
    for step in LADDER:
        if proj <= PROJECT_LIMIT_GB:
            break
        if step.startswith("stride4"):
            stride2 = 4
        else:
            skip.append(step)
        proj = project(TEST_STRIDE, skip, stride2)
        decisions.append(f"ladder step {step}: projected {proj:.0f} GB")
    if proj > PROJECT_LIMIT_GB:
        problems.append(f"projected {proj:.0f} GB after the whole ladder")
    lines += [f"Test frames {frames}. KB per compressed map, mean by column: " + ", ".join(f"{k} {np.mean(v):.0f}" for k, v in sorted(sizes.items())) + ".\n"]
    lines += ["Projection: " + "; ".join(decisions) + f". GPU so far (pilot): {store.gpu_hours():.2f} GPU-h.\n"]
    lines += ["## Problems\n", "\n".join(f"- {p}" for p in problems) or "None.", "\n## Every shard\n"] + table
    store.save_text(ROOT / "reports" / "pilot.md", "report", "\n".join(lines) + "\n")
    print("\n".join(lines[:6]), flush=True)
    if problems:
        print("PILOT FAILED:", *problems[:30], sep="\n  ", flush=True)
        sys.exit(1)
    store.save_json(ROOT / "plan.json", "plan", {"stride": TEST_STRIDE, "skip": skip, "seed1_stride": stride2, "projected_gb": proj})
    print("PILOT PASSED", flush=True)


if __name__ == "__main__":
    main()
