"""docs/results/explore-b1-gated-normaliser.md from the B1 pieces (b1_report.py, b1_realworld.py, the control records, the ledger).

  python -m explore.gate.b1_doc       # needs the same environment as explore.gate.b1_report
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.gate.paths import OUT  # noqa: E402
from scoreboard.metrics import COLUMNS as MCOLS  # noqa: E402

B1 = OUT / "b1"
V4 = OUT.parent.parent / "scoreboard_v4"
CD, F05 = MCOLS.index("chamfer_m"), MCOLS.index("f05")


def control() -> dict:
    c = np.load(B1 / "ctl/records/test/fifth/s0/sbev_grt_CR__cdmin/c-rain_s3__r-rain_s3__outdoor_fifth.npz")
    o = np.load(V4 / "records/test/fifth/s0/sbev_grt_CR__cdmin/c-rain_s3__r-rain_s3__outdoor_fifth.npz")
    pos = {int(r): i for i, r in enumerate(o["row"])}
    idx = [pos[int(r)] for r in c["row"]]
    out = {"n": int(len(idx))}
    for name, col in (("cd", CD), ("f", F05)):
        a, b = c["rec"][:, col].astype(float), o["rec"][idx, col].astype(float)
        out[name] = {"max_abs": float(np.abs(a - b).max()), "mean_abs": float(np.abs(a - b).mean()), "mean_stored": float(b.mean()), "mean_control": float(a.mean())}
    return out


def ledger() -> tuple:
    rows = [json.loads(x) for x in (V4 / "ledger/explore.jsonl").read_text().splitlines()]
    return sum(r["gpu_s"] for r in rows) / 3600, rows


def main() -> None:
    s = json.load(open(B1 / "summary.json"))
    gate = json.load(open(B1 / "gate.json"))
    rw = json.load(open(B1 / "realworld.json")) if (B1 / "realworld.json").exists() else None
    rw_path = OUT.parent.parent / "realworld_v4/explore/classical-learned/b1/realworld.json"
    rw = json.load(open(rw_path)) if rw_path.exists() else rw
    ctl = control()
    gpu_h, lrows = ledger()
    tables = (B1 / "report_tables.md").read_text()
    extra = (B1 / "report_extra.md").read_text()
    m = s["mean_diffs"]
    sh = s["gated_share"]
    fo = ["fifth", "central", "ptbreeze"]
    rain = [f"rain_s{l}" for l in (1, 2, 3, 4)]
    L = []
    w = L.append
    w("# Explore B1: gated noise-floor normaliser inside C+R-GRT (EXPLORATORY)\n")
    w("**EXPLORATORY, not a claim.** Development folds only (fifth, shadyside.central, ptbreeze), simulated weather (radar protocol v3.2, ASSUMED radome film), seed 0, no training, "
      f"{gpu_h:.2f} GPU-h (ledger line `explore`, stop 4.5; GPU 1). Final folds and Tartan/AOP never read. Specification (committed before any normalised map or score): "
      "`docs/designs/explore-classical-learned.md` section 9. Branch `explore/classical-learned`. Code: `explore/gate/b1_*.py`.\n")
    w("## 0. Summary\n")
    w(f"- **Pre-registered kill condition is met:** the gain at rain S3 does not reproduce on all three folds. B1 minus C+R-GRT at rain S3 (Chamfer m, 95% CI): fifth {s['s3_gain']['fifth'][0]:+.3f} [{s['s3_gain']['fifth'][1]:+.3f}, {s['s3_gain']['fifth'][2]:+.3f}], "
      f"central **{s['s3_gain']['central'][0]:+.3f} [{s['s3_gain']['central'][1]:+.3f}, {s['s3_gain']['central'][2]:+.3f}] (worse)**, ptbreeze {s['s3_gain']['ptbreeze'][0]:+.3f} [{s['s3_gain']['ptbreeze'][1]:+.3f}, {s['s3_gain']['ptbreeze'][2]:+.3f}]. "
      f"The other half of the condition is not met: the clean cost is {s['clean_cost_mean']:+.4f} m (mean over the folds, CI [{s['clean_cost_ci'][0]:+.4f}, {s['clean_cost_ci'][1]:+.4f}]; limit 0.02 m).")
    w(f"- **Where it helps and where it does not.** The gate (threshold {gate['tau_db']:.2f} dB, set from clean validation frames) switches the normaliser on for {100 * np.mean([sh[f]['rain_s2'] for f in fo]):.0f}% of rain S2 and S3 frames, "
      f"{100 * np.mean([sh[f]['rain_s4'] for f in fo]):.0f}% of S4 and {100 * np.mean([sh[f]['rain_s1'] for f in fo]):.0f}% of S1, and for 0-2% of every other row (false-gate rate on clean {100 * np.mean([sh[f]['clean'] for f in fo]):.1f}%). "
      f"Inside Simple-BEV the repair is large where C+R-GRT is badly broken by rain (ptbreeze rain S3 {s['s3_gain']['ptbreeze'][0]:+.3f} m), small on fifth (-0.12 at S3, -0.35 at S4) and negative on central at S1-S3 (+0.04 to +0.07 m; central's C+R-GRT loses little in rain, so the normaliser's distortion costs more than it repairs). "
      f"Mean over the folds, B1 minus C+R-GRT: rain S1 {m['rain_s1|G|cd']:+.3f}, S2 {m['rain_s2|G|cd']:+.3f}, S3 {m['rain_s3|G|cd']:+.3f}, S4 {m['rain_s4|G|cd']:+.3f} m.")
    w(f"- **Against C+R-CFAR** (mean over the folds, B1 minus C+R-CFAR; negative = B1 ahead): rain S1 {m['rain_s1|C|cd']:+.3f}, S2 {m['rain_s2|C|cd']:+.3f}, S3 {m['rain_s3|C|cd']:+.3f}, S4 {m['rain_s4|C|cd']:+.3f} m. "
      "So B1 brings C+R-GRT roughly level with C+R-CFAR in rain on average (ahead at S3-S4, behind at S1), but by fold: ahead only on ptbreeze; on central still 0.09 m behind at S3.")
    w(f"- **mCE against C+R-CFAR** (C+R-GRT -> B1): fifth {s['mce']['fifth']['mce_g']:.3f} -> {s['mce']['fifth']['mce_b1']:.3f}, central {s['mce']['central']['mce_g']:.3f} -> {s['mce']['central']['mce_b1']:.3f}, "
      f"ptbreeze {s['mce']['ptbreeze']['mce_g']:.3f} -> {s['mce']['ptbreeze']['mce_b1']:.3f}. **The worst row does not change** (mud S3 / S4: B1 never gates on mud, so mud is untouched; C+R-GRT stays 1.06 / 1.58 m behind C+R-CFAR on mud S3 / S4).")
    w("- **Real-world** (primary windows, descriptive): the gate is off on "
      + ", ".join(f"{k} {100 * v['gated_share']:.1f}%" for k, v in rw["conditions"].items()) + " of the frames; B1 minus C+R-GRT: "
      + ", ".join(f"{k} {v['b1_minus_G'][0]:+.3f} m" for k, v in rw["conditions"].items()) + ". No rain in the captures, so this tests only that the gate does not fire on real data.")
    w("- **Extra, post-hoc (section 7):** A's cue selector already routes rain frames to C+R-CFAR, so B1 and A's selector are substitutes: with B1 as the GRT arm the selector's mean Chamfer is 1.002 (20 weather rows) either way. "
      "B1 improves C+R-GRT alone (1.172 -> 1.097 on the weather rows) but not the combination.\n")
    w("## 1. What was run\n")
    w("Exactly the specification of design section 9. Per radar frame the gate cue `g_near` (mean over range bins 8-63 of the per-bin noise-floor excess in dB over the frozen reference `ref.npz`, sha256 `f46769b0...3885b43`) is computed from the "
      f"(degraded) I/Q; if `g_near > tau` the GRT map is replaced by GRT's map on the per-bin-normalised I/Q (the `bin` form of the 11/8-11/10 Explore, frozen reference, same on all folds), else the stored Track A map is kept. "
      f"`tau` = {gate['tau_db']:.3f} dB = the 99th percentile of `g_near` over the 141 clean validation frames of the reference set (recomputed; the median floor profile reproduces `ref.npz` to {gate['ref_median_rel_diff']:.0e}; clean validation percentiles 0 / 50 / 90 / 99 / 100: "
      + " / ".join(f"{x:.1f}" for x in gate["g_near_percentiles_0_50_90_99_100"]) + " dB). The Track A C+R-GRT networks (seed 0, one per fold, unchanged weights, operating point `cd_min` of each fold) were forwarded on the gated frames only, "
      "with `--code-root MSCV-Capstone-trackA-code` (98b19dc, the code-hash guard passes); every ungated frame keeps its stored Track A record, so B1 differs from C+R-GRT only on gated frames. "
      "37,876 gated frames were forwarded in all (22% of the frames of the 17 radar variants on the three folds; 97% of them in rain).\n")
    w("**Pipeline checks.**\n")
    w(f"- Maps: GRT's map recomputed on the GPU pipeline with the degradation but *without* the normaliser equals the stored v3.2 map to at most 1 uint8 level (rain S3 fold fifth, 64 gated rows; clean, 21 rows; 0.00% of cells differ by more than 0).")
    w(f"- Gate cue: the thermal floor recomputed from the I/Q read here equals the cue cache of experiment A (relative difference 0.0, 20 frames of clean and rain S3).")
    w(f"- **Control (forward noise):** the C+R-GRT network re-forwarded with the stored unnormalised maps on the {ctl['n']:,} gated frames of fold fifth rain S3 does *not* reproduce the stored Track A records bit for bit (a different GPU, bf16): "
      f"per-frame Chamfer |difference| mean {ctl['cd']['mean_abs']:.4f} m, max {ctl['cd']['max_abs']:.3f} m; mean {ctl['cd']['mean_control']:.4f} against {ctl['cd']['mean_stored']:.4f} m stored (a difference of {ctl['cd']['mean_control'] - ctl['cd']['mean_stored']:+.4f} m on the mean); "
      f"F@0.5 mean |difference| {ctl['f']['mean_abs']:.4f}. So differences of about 0.001-0.003 m on rows with 1% gated frames are forward noise, not an effect; the rain differences (0.04-1.5 m) are far above it.\n")
    w("## 2. Results per fold (Chamfer in m at each column's `cd_min`; F@0.5 differences beside it)\n")
    w("`gated frames` = share of the row's frames the gate switched on. Differences are paired 10 s block bootstrap (2,000 resamples, seed 0, the fold's shared weights, `sbev.report`); `*` = the CI excludes 0. "
      "Radar-absent is identical to C+R-GRT by construction (no radar input, never gated).\n")
    w(tables)
    w("## 3. The questions of the design, answered\n")
    w(f"1. **Does the S3 gain reproduce inside Simple-BEV on all three folds?** No: fifth and ptbreeze yes, central no ({s['s3_gain']['central'][0]:+.3f} m, worse). Kill condition met.")
    w("2. **Is B1 ahead of C+R-CFAR at rain S1-S4?** Not in general (section 2): ahead only on ptbreeze at S2-S4; on fifth within the CI at S3-S4 and behind at S1-S2; on central behind at S1-S3 and level at S4. Mean over the folds: "
      + ", ".join(f"{r} {m[r + '|C|cd']:+.3f}" for r in rain) + ".")
    w(f"3. **Clean cost.** B1 minus C+R-GRT on clean: {', '.join(f'{f} {s['clean_cost_by_fold'][f]:+.4f}' for f in fo)} m (the gate fires on {100 * np.mean([sh[f]['clean'] for f in fo]):.1f}% of clean frames; the night rows share the clean radar). No row outside rain moves by more than 0.003 m (forward noise level).")
    w("4. **mCE and worst row.** Section 2 (mCE table). mCE improves on fifth and ptbreeze, is unchanged within its CI on central; the worst row (mud) is unchanged on every fold.\n")
    w("## 4. Real-world check (primary windows of the red-rover captures, descriptive)\n")
    w("Same gate (same `tau`), normaliser and reference; fold-fifth C+R-GRT checkpoint (Track A, unchanged); the capture store; per-capture `g_near` is the capture's own I/Q. Chamfer m / F@0.5; CIs by the 10 s block bootstrap of `realworld/v4_score.py`.\n")
    w("| condition (frames / blocks) | gated frames (primary windows) | C+R-GRT | C+R-GRT+B1 | C+R-CFAR | B1 - C+R-GRT | B1 - C+R-CFAR |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for k, v in rw["conditions"].items():
        mm = v["means"]
        w(f"| {k} ({v['frames']} / {v['blocks']}) | {v['gated_frames']} ({100 * v['gated_share']:.1f}%) | {mm['G'][0]:.3f} / {mm['G'][1]:.3f} | {mm['b1'][0]:.3f} / {mm['b1'][1]:.3f} | {mm['C'][0]:.3f} / {mm['C'][1]:.3f} | "
          f"{v['b1_minus_G'][0]:+.3f} [{v['b1_minus_G'][1]:+.3f}, {v['b1_minus_G'][2]:+.3f}] | {v['b1_minus_C'][0]:+.3f} [{v['b1_minus_C'][1]:+.3f}, {v['b1_minus_C'][2]:+.3f}] |")
    w("")
    pc = {c: x for v in rw["conditions"].values() for c, x in v["per_capture"].items()}
    w("Gate behaviour per capture (all test rows of the capture / of them in the primary windows): " + "; ".join(f"{c}: {x['gated_all']} of {x['rows_all']} / {x['gated_kept']} of {x['kept']}" for c, x in pc.items())
      + ". The gated rows outside the primary windows are mostly the indoor and desk segments excluded by the window labels (near-range returns); inside the primary windows the gate is off on 99% of frames, and B1 equals C+R-GRT there up to forward noise. Real rain is not in the captures, so the real data neither confirms nor contradicts B1's gain.\n")
    w("## 5. What this says about the next step (exploratory read)\n")
    w("- B1 is a cheap partial repair of GRT's rain loss that depends on the ASSUMED radome film (a large part of GRT's simulated rain loss is film plus clutter, per the earlier Explore); it helps most where GRT is hurt most (ptbreeze) and can hurt where it is hurt least (central). A fixed gate on a near-range cue is not enough to say when the normaliser pays.")
    w("- It leaves the worst row, mud S3 / S4, and radar-absent untouched: those are the other half of the complementarity (GRT out of distribution under a blocked radar), and the cue-based selector of experiment A is what handles them (it sends them to CFAR).")
    w("- Combined with A's selector (section 7) B1 adds nothing: the selector already sends rain to CFAR.")
    w("- C / D-lite: see the note to main; the short version is that the row-level complementarity is already captured by a free selector and the remaining headroom is frame / cell level, where A found no cue signal.\n")
    w("## 6. Budget\n")
    w(f"GPU-h on the `explore` ledger line: **{gpu_h:.2f}** (stop 4.5; the estimate was 2.5-3). Steps (wall time x 1 GPU, failed steps included):\n")
    for r in lrows:
        w(f"- {r['gpu_s'] / 3600:.3f} GPU-h: {r['stage']}")
    w("\nThe real-world steps were first booked to the capture store's ledger by mistake (the budget CLI follows `IQ1M_DATA`); they were moved to the formal `explore` line and the stray file removed. "
      "`gpu_step.sh` now pins the ledger store.\n")
    w("## 7. Extra, post-hoc (not in the B1 specification): B1 as the GRT arm of A's selector\n")
    w("Added after seeing the B1 results, to size what is left for a trained gate. A's leave-one-fold-out selectors (S-ii radar cues, S-iii radar + camera cues; fitted in experiment A, never on a B1 number) choose C+R-GRT or C+R-CFAR per frame; here the same choice bits pick between B1 and C+R-CFAR instead. "
      "Mean Chamfer in m over the rows of the set; CIs of the paired differences on the test frames.\n")
    w(extra)
    w("## 8. Deviations and caveats\n")
    w("- No deviation from the specification of section 9. Two pipeline notes: the real-world GPU steps were booked to the wrong ledger store and corrected (section 6); the first attempts of the forward stages stopped on a missing `model_kind` in the Track A code root (a one-line `getattr` fix in `b1_forward.py`; failed steps are booked).")
    w("- Only gated frames were forwarded; the other frames are Track A's stored records. The control shows the re-forward is not bit-identical, so a B1 record on a gated frame carries the forward noise of section 1 (mean about 0.006 m per frame; averaged out in the means).")
    w("- Simulated weather; the film term of the rain model is ASSUMED, and the earlier Explore found that a large part of GRT's simulated rain loss depends on it. The reference `ref.npz` comes from clean validation frames of central and ptbreeze (label-free; for folds central and ptbreeze this overlaps their own traces' other rows). `tau` is the 99th percentile of 141 frames, so it is close to their maximum and, on the heavy tail of clean near-range returns, gates only 0-2% of non-rain frames but also only about 21% of rain S1 on fifth.")
    w("- Rain S1-S2 are gated partly (S1: 21% / 64% / 93% of frames by fold), so those rows mix normalised and unnormalised maps. Seed 0; one network per fold; mud, snow and smoke are essentially never gated by construction.\n")
    w("## 9. Reproduce\n")
    w("`explore/gate/run_b1_gate.sh` (gate cue, CPU), `python -m explore.gate.b1_gate tau`, `explore/gate/run_b1_gpu.sh maps | control | forward | rw-maps | rw-forward` (GPU 1, ledger via `gpu_step.sh`), `python -m sbev.score records` on the B1 store (`SCOREBOARD_ROOT=V4_ROOT=<OUT>/b1/v4`), "
      "`python -m explore.gate.b1_report`, `python -m explore.gate.b1_realworld records | report`, `python -m explore.gate.b1_doc`. Tests: `tests/test_explore_gate.py`.\n")
    out = REPO / "docs/results/explore-b1-gated-normaliser.md"
    out.write_text("\n".join(L) + "\n")
    print("written", out)


if __name__ == "__main__":
    main()
