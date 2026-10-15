# Handoff: next steps after the 10/14 council (for the research session)

Read `CLAUDE.md` first. Rules that bind here: > 1 GPU-h needs Po-Lin's OK; long jobs in tmux (`sweep` queue, GPU 0,
`data_s4/logs/jobs/<id>.log`); log every result in `docs/experiments.md` + a Notion Experiments Log row; Chinese to
Po-Lin, English in files. Full reasoning: `docs/council/council-report-20261013-185222Z-qdbc0bf43.html`.

## Decision

Do not start GRT decoder fusion (T2) now. Do not start a new D\*. This week is CPU only and decides everything else.
Gate 1 (10/26) ships g1 + the override selector with confidence intervals as the Oshkosh "reliability layer", and
proposes a rewritten night bar. T2 runs only if the fork below says so, behind a written kill criterion.

## Where things stand (one glance)

| item | number |
|---|---|
| claim 1 (C+R ≤ min(R, C), 16 rows) | g1: 13 / 13 / 15 of 16 on fifth (3 seeds), 11 / 16 on ptbreeze |
| night S3 sub-bar (C+R ≤ R = 0.518) | g1 0.656 ✗; override 0.577 ✗ (fifth), 0.699 vs R 0.660 ✗ (bike); physics gate 0.511 ✓ on fifth only |
| claim 2 (C+L+R ≤ C+R, 14 LiDAR-failure rows) | g1 9 / 14, worst +0.7 to +1.5 m (Hahner); D+H 9 / 14, worst +0.13 to +0.32 (smoke plume) |
| override vs "C+R always", 16-row mean | 0.643 vs 0.649 (fifth), 1.047 vs 1.079, 1.118 vs 1.135 (ptbreeze); **post hoc, no CIs** |
| the override's real evidence | bike night S3: 0.699 vs g1 1.210 (0.51 m, 7× the seed spread of 0.07 m) |
| per-frame oracle | 0.550 (16 rows), 0.477 at night S3 |
| camera alone at night S3 | 1.628 m (empty map 5.59): **not blind, 3× worse than radar**. Never write "camera is blind". |

## This week, in order (all CPU, no approval needed)

1. **Per-cell oracle bound.** For each of the 16 claim-1 rows on fifth, build the map where every cell takes the
   GT value if any available mode (C+R, R; C+L+R on LiDAR rows) has it, else C+R's value; score Chamfer.
   Report per row next to the per-frame oracle (0.550; night S3 0.477) and C+R. Inputs: `data_s4/results/chamfer/*`
   is per frame only, so use the stored prediction maps under `data_s4/cache/fusion_bev/<run>/` and the radar
   caches `cache/radar_bev/t_*`; GT = `cache/lidar_bev/clean/<trace>/occ.npy`. Output
   `results/sweep/percell_oracle_outdoor_fifth.md`.
2. **Paired CIs for the override.** Extend `eval/selector.py --v2` to dump the per-frame Chamfer of the chosen
   mode (override variant) to `results/chamfer/sel_override_<run>_<row>/<trace>/metrics.npz`, then run
   `eval/bootstrap_ci.py` (10 s blocks, 2000 resamples) override vs `fusion_<run>_<row>_CR` for the 16-row mean
   and for night S3, on fifth, ptbreeze.back, ptbreeze.out. Lead the report with bike night S3.
3. **Claim 2 audit.** The LiDAR health signal already exists: `u_lidar` in `eval/availability.py` = min(ray-cast
   observability, far-reach fraction / FAR0), frame level, TAU_L 0.36 (Hahner S3 / S4 AUROC 0.93 / 0.99). Score it
   once on the 14 claim-2 rows: which rows the override fixes, which not, and why. Known miss: the smoke plume is a
   local failure the frame-level u_L cannot see; test a per-sector u_L (same two terms, per azimuth sector) on
   those rows. One shot; Hahner is never tuned to.
4. **Night-S3 camera audit.** Camera-only Chamfer at night S1–S4 vs a constant-prior map and vs radar; state
   plainly how much camera signal remains. Goes into the Gate 1 report instead of "blind".
5. **Po-Lin:** send the letter to Tianshu today (hooking GRT's decoder tokens; the draft exists). It costs nothing
   and is the only way T2 can exist before 11/9.

## Fork (decide by 10/24, before Gate 1; write the outcome in `docs/experiments.md` first)

- **T2 is alive** only if (1) at night S3 the per-cell oracle is clearly below the per-frame oracle (≤ 0.40 vs
  0.477), and (2) Tianshu has consented. Then: a 2 GPU-h level-B pilot (zero-init cross-attention from the camera
  polar-BEV features into the cached decoder tokens, fifth only, 25–50 % camera dropout, degraded rows in
  training). Kill: night S3 C+R ≥ 0.55 m on fifth → stop T2 for good. Pass → T2 at level B is the Gate 2 (11/9)
  bet, same kill; level A (encoder-token cache, 120 GB) does not fit the calendar and is out.
- **Otherwise** drop T2. The remaining GPU (needs Po-Lin's line) goes to: g1 retrained with *degraded-camera
  dropout* (when the camera's u_C < TAU_C in a training frame, also zero its present flag, ≈ 10 GPU-h). This tests
  the "BCE never rewards fallback" story at a tenth of T2's price and, if it works, is the adaptive method Po-Lin
  wants. Then a third fold of g1 for the override CIs (≈ 10–12 GPU-h).

## Gate 1 report (10/26) must contain

- The nine-mechanism table with the one shared failure, as a finding.
- g1 + override with CIs on three traces; the override labelled post hoc; the bike night-S3 row first.
- Claim 2 numbers with worst cases, and the LiDAR-health audit.
- The per-cell oracle: the headroom any per-cell method could ever win.
- A proposed bar change for Matt to pre-register: night S3 as bounded regret with a CI (or a reliability-map
  AUROC), argued from the fact that nothing meets "C+R ≤ R at night S3" on both folds.
- Rig day (week of 10/19): capture real radome blockage and stops with LiDAR GT; it is the only non-simulator
  judge of the radar entropy flag.

## Do not

- Start T2 before the fork; build the 120 GB encoder cache; stage caches on local disk (pod restarts).
- Tune anything on Hahner; train single-sensor models on degraded data.
- Quote GRADE's 30 % as transferable (it is smoke, end-to-end retraining, and 37 % in clear weather too).
- Spend GPU before the CPU items above are logged.

## Outcome (10/14, written after items 1–4 ran; `docs/experiments.md` 10/14 council entry)

- Item 1: night S3 per-cell oracle 0.481 ({C+R, R}) / 0.441 (+ camera) vs per-frame 0.482 / 0.477 → **fork criterion not met; T2 dropped by the rule** (Tianshu had consented).
- Item 2: override vs C+R-always, 16-row mean, resolved on all three traces (−0.006 / −0.032 / −0.017); night S3 vs g1 −0.079 / −0.450 / −0.269; vs radar still +0.06 / +0.10 / +0.17.
- Item 3: frame-level u_L removes the Hahner / S4 catastrophes but over-flags our own smoke S3 and sector rows (loses up to 0.22 m); per-sector u_L does not recover the plume; per-cell oracle 0.276 on Hahner S3 vs best rule 0.654.
- Item 4: night S3 camera 1.628 beats the constant prior (3.771) in 96 % of frames: not blind, 3× worse than radar.
- Next GPU (needs Po-Lin's line): g1 with degraded-camera dropout (≈ 10 GPU-h), then a third fold for the override CIs (≈ 10–12 GPU-h).
