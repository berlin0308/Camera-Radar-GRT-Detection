# Notes on `docs/paper-goal.md`

`docs/paper-goal.md` is Po-Lin's verbatim handoff and is not edited. Dated corrections to it live here.

- 2026-10-07, §5.1 ("The current C+R is 0.82, against 0.81 for 'pick the best single sensor per row'"): that is the 10/02 25-row value of the first sweep heads. Current values (residual head `avail_resid_g1`, fifth, validation thresholds, `eval/claim_report.py --rows`): 16 trained rows (clean + S1–S3) 0.649 vs 0.733; 21 rows (+ S4) 0.763 vs 0.869; 21 without mud S3 / S4 0.632 vs 0.695. "Best single sensor per row" is an oracle, not a rule. Claim 1 is still not met (C+R > R at night S3 and smoke S2 / S3). Source: `docs/plan.md` changelog 2026-10-07, `docs/experiments.md` 2026-10-07.
- 2026-10-08, §1 ("Primary: ICCV 2027"): Po-Lin's preliminary decision (to confirm with Matt on 10/12) is RA-L primary, ICCV only if the review's section-5 conditions hold at 1/15; headline = direction A. Source: `docs/plan.md` changelog 2026-10-08.
