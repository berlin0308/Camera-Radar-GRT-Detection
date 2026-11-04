"""Rewrites data_s4/scoreboard/STATUS.md from what is on disk: done, running, missing, cost so far, known problems.

  python -m scoreboard.status            # once
  python -m scoreboard.status --watch 300  # every 5 minutes until SB2 C finished
"""
import argparse
import subprocess
import time

from scoreboard import store
from scoreboard.defs import DATA, FOLDS, ROOT, SEEDS, input_key, stored_columns

KNOWN = """- **Final traces in dev-fold training.** Protocol v3 item 1 says the final folds are never trained, but `fusion.token_adapter_scale.fold_items` trained all development models on 4,177 frames of `shadyside.west` and `edgewood`, and 602–696 of the 1,500 validation frames behind each stored R1 are theirs. Reported for Po-Lin; nothing retrained. Scoreboard computations exclude them, so our validation frames are 1,113 / 1,057 / 874.
- **ptbreeze validation is all handheld.** Once final traces are removed and GRT's traces have no validation rows, the fold's validation frames come from fifth and shadyside.central. n and F-max for this bike fold are selected on handheld frames.
- **Baselines share traces with their validation frames**, as the brief specifies. `fixed_loto` measures the effect on n; see `baselines/<fold>/selection.json`.
- **C and L have one operating point**: binary maps, no logits. No curves or F-max for them.
- **`hsmoke_*` rows are CC BY-NC derived** (rule 11, flagged `nc_derived`): not for the Oshkosh deliverable.
- **Logit floor:** levels clip at logit ≤ −9.9, so top-k deeper than that gets ties (mostly raw GRT on dead radar rows).
- **Every 2nd GT row** for logit-derived records, to stay in the disk budget. `op="stored"` and R, C, L records keep every GT row.
- **Depth-based camera caches are not bit-reproducible from today's code** (smoke, rain, snow: about 2 % of occupied cells, cause unknown; reported by Explore, `docs/designs/camera-features-pilot.md` on `explore/camera-features`, not checked here). No effect on this store: every camera input is read from the stored `camera_bev` caches, none is regenerated, and the pilot compares each shard with stored scores on the same rows.
- **Logits depend slightly on batch composition.** A rerun of the same batch is identical, but batch size 7 or 1 against 32 moved logits by up to 0.125 (bf16 autocast rounding; 1 test on 64 frames of one model). So stored scores and logit-derived records are close, not bit-equal: pilot, 1,128 shards, mean Chamfer within 0.0066 m (bar 0.01), F@0.5 within 0.0006, largest single-frame Chamfer change 1.0 m on a sparse frame. GRT logits agree with `prob.npy` on all 68 pilot shards. Thresholds closer than about 0.1 logit are not meaningfully different.
- **`ap_grid_T` depends on its grid and on counting an empty frame as precision 0**; on clean, RALF's lead over RAA disappears on the 0.1 grid. See "AP@0.5 sensitivity" in `reports/tier2_summary.md`. Do not rank methods on it.
- **`pilot/` (7.5 GB) is not for analysis.** It stays until Po-Lin or main says to remove it.
- **458 logit manifest lines carry `+dirty`**: uncommitted edits elsewhere under `scoreboard/` when the runs started. The forward, metric and definition code was already committed; `reports/tier2_check.md` confirms the shards.
- **Everything is exploratory** until Po-Lin adopts a rule. The gate is `PROPOSED`.
"""


def count(pattern: str) -> int:
    return sum(1 for _ in ROOT.glob(pattern))


def sessions() -> str:
    r = subprocess.run(["tmux", "ls"], capture_output=True, text=True)
    return "\n".join(f"- `{x.split(':')[0]}`" for x in r.stdout.splitlines() if x.startswith("sb")) or "None."


def tail(name: str) -> str:
    f = DATA / "logs/jobs" / name
    if not f.exists():
        return "not started"
    lines = [ln for ln in f.read_text(errors="replace").splitlines() if ln.strip() and "Warning" not in ln]
    return lines[-1][:150] if lines else "started"


def snapshot() -> dict:
    expected = sum(len({input_key(r, m[1]) for r in rows}) * len(SEEDS) * len(ts) for m, rows in stored_columns().items() for ts in FOLDS.values())
    t1 = [f"- Baselines (`baselines/<fold>/`): selection written for {', '.join(f for f in FOLDS if (ROOT / 'baselines' / f / 'selection.json').exists()) or 'none'}; test curves for {', '.join(f for f in FOLDS if (ROOT / 'baselines' / f / 'test/fixed.npz').exists()) or 'none'}.",
          f"- Records of baselines and R, C, L: {count('records/test/*/*.npz')} shards. Reconciliation: {'`reports/tier1_check.md`' if (ROOT / 'reports/tier1_check.md').exists() else 'not yet'}.",
          f"- Gate table: {'`reports/gate_tier1.md`' if (ROOT / 'reports/gate_tier1.md').exists() else 'not yet'}.",
          f"- Last line of `logs/jobs/sb_tier1.log`: `{tail('sb_tier1.log')}`"]
    t2 = [f"- Pilot: {'passed, `reports/pilot.md`, `plan.json`' if (ROOT / 'plan.json').exists() else 'not passed yet'}.",
          f"- Logits on test: {count('logits/test/*/s*/*/*/*/meta.json')} of {expected} shards; GRT {count('logits/test/*/grt/*/*/meta.json')} of 68. On validation: {count('logits/val_*/*/s*/*/*/*/meta.json')} shards.",
          f"- Records from logits: {count('records/*/*/s*/*/*.npz')} shards. Curves: {count('curves/*/*/s*/*/*.npz') + count('curves/*/*/grt/*.npz')}. Fine curves: {count('curves_fine/*/*/s*/*/*.npz') + count('curves_fine/*/*/grt/*.npz')}. Attribution: {count('attribution/*/*/*/*.npz')}. Gate maps: {count('gates/*/*/*/*.npz')}. Sheets: {count('sheets/*/*.png')}.",
          f"- F-max: {'`opoints.json`' if (ROOT / 'opoints.json').exists() else 'not yet'}. Gate tables: {', '.join(f'`reports/gate_tier2_{o}.md`' for o in ('r1', 'fmax') if (ROOT / f'reports/gate_tier2_{o}.md').exists()) or 'not yet'}. Summary: {'`reports/tier2_summary.md`' if (ROOT / 'reports/tier2_summary.md').exists() else 'not yet'}. Integrity: {'`reports/tier2_check.md`' if (ROOT / 'reports/tier2_check.md').exists() else 'not yet'}.",
          f"- `sb_tier2_A.log`: `{tail('sb_tier2_A.log')}`", f"- `sb_tier2_B.log`: `{tail('sb_tier2_B.log')}`", f"- `sb_tier2_C.log`: `{tail('sb_tier2_C.log')}`"]
    return {"1 Tier 1": "\n".join(t1), "2 Tier 2": "\n".join(t2), "3 Cost": f"{store.gpu_hours():.2f} GPU-h by the ledger of the 40 approved, plus under 0.1 GPU-h of sample and smoke runs not in it; hard stops at {store.GPU_STOP_H} GPU-h and {store.DISK_STOP_GB} GB.",
            "4 Running": sessions(), "5 Known problems": KNOWN}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--watch", type=int)
    a = ap.parse_args()
    while True:
        store.status_write(snapshot())
        if not a.watch:
            break
        log = DATA / "logs/jobs/sb_tier2_C.log"
        if log.exists() and "SB2 C DONE" in log.read_text(errors="replace"):
            store.status_write(snapshot())
            break
        time.sleep(a.watch)
