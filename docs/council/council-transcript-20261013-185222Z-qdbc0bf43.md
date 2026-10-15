# LLM Council transcript — 2026-10-13T18:52:22Z — sha dbc0bf43

MODE: Standard (auto-selected — default). Workspace scan: CLAUDE.md, memory/, docs/status-2026-10-14.md (context carried in the framed question). Journal lookup: no prior runs.

## Framed question (with bias flags)

DECISION: What should Po-Lin start next for the MSCV capstone paper: (a) the override selector route (zero-parameter frame-level selection on top of the trained g1 fusion head, validated with paired CIs and a third fold), (b) GRT decoder fusion (a zero-init adapter injecting camera / LiDAR features into the frozen GRT radar model's BEV queries or decoder tokens), or (c) a direction not yet considered, or a sequence of these in the remaining ~5 weeks?

CONTEXT:
- Project: camera + radar (+ LiDAR) BEV occupancy fusion on GRT (frozen radar foundation model, GRT-Small) for adverse weather. Sponsor Oshkosh (deliverable: 3D-detection readout + a per-cell reliability layer; official wording "perception reliability"), advisor Matt, GRT authors Tianshu (WiSE Lab). Metric: Chamfer distance in metres. Benchmark: I/Q-1M, the 7 traces GRT held out (3 handheld, 4 bike), simulated degradations night / rain / snow / smoke / mud x 4 severities; two leave-one-location-out folds run (fifth, ptbreeze).
- Paper claims: (1) C+R <= both single sensors on 16 rows; (2) C+L+R never worse than C+R when LiDAR fails (14 rows incl. Hahner, an untouched mismatched LiDAR simulator used as judge). Target RA-L primary; ICCV 2027 only if a method clearly beats the residual head by the 2027-01-15 stop-loss.
- Where we stand (10/14): the trained gated head g1 (per-cell learned gate, residual on the radar logit, 17 availability input channels) is the reference: claim 1 = 13 / 13 / 15 of 16 across three seeds on fifth, 11 / 16 on ptbreeze; the hard sub-bar (C+R <= R at night S3) failed in every seed (0.656 vs radar 0.518); claim 2 = 9 / 14 with worst case +0.7 to +1.5 m on Hahner rows (the head trusts a cluttered LiDAR). Seed spread on smoke rows up to 0.07 m.
- Nine mechanisms tried, eight fail their pre-registered bars: calibrated anchor (temperature); STF entropy cue; RAF-style supervised reliability map; learned monotone gate (saturates at 1); physics gate a = u (the only run passing the night bar, 12 / 16, but fails through a single-threshold cliff; 5 / 16 on ptbreeze); D* evidential fusion v1 / v2 / v3 (10 / 8 / 7 of 16; v2 gives the best Hahner transfer 0.675; v3 added a radar term from ego-speed x cube entropy and failed Gate 1); Cosmos generative camera degradation (no-go). Common failure: learned reliabilities never switch a blind sensor off (BCE does not reward fallback; the learned signals are simulator-specific); physics gates fail on the decision rule, not the signal.
- Selector D (10/09, zero parameters, frame-level): loses to "C+R always" on both folds (fifth 1.011 vs 0.649). D-v2 (10/14, pre-registered: radar health from cube entropy + ego-speed) improved to 0.704 but still fails the bar; ego-speed adds nothing (the stopped-radar penalty is mostly scene, ~1.6x real). A post-hoc "override" rule (C+R by default; radar alone only when the camera is blind AND the radar is healthy by entropy; C+L+R when LiDAR is healthy) is below C+R-always on all three test traces (0.643 vs 0.649; 1.047 vs 1.079; 1.118 vs 1.135); the gain comes almost entirely from night S3; it was designed after seeing the data; no CIs yet; the fifth margin is likely inside the CI. The per-frame oracle (0.550) shows headroom.
- Po-Lin's stated preference: a hard frame-level switch feels "uncivilised"; he wants a fusion-like / adaptive method. He was told the evidence favours "soft fusion by default + hard override under hard failure" and was offered (i) a per-cell oracle bound (CPU) and (ii) a soft student trained to match the override teacher via a fallback-consistency loss (~10 GPU-h).
- GRT decoder fusion (T2): GRT pipeline = spectrum -> encoder tokens (range-Doppler, 2049 x 512) -> 1024 BEV queries -> decoder tokens (1024 x 512; cached losslessly for fifth, 11 GB) -> linear unpatch -> logits. Camera has fine bearing / poor depth; radar fine range / poor bearing: injecting camera features at the query level lets bearing and range combine before the decision, whereas late fusion of probability maps cannot un-blur the radar. Evidence: GRADE (MobiCom '26) concatenating image features before GRT's decoder cut Chamfer 30 % in smoke. Cost: injection at decoder tokens (level B) ~10-20 GPU-h using the cache; at the queries (level A) 20-40 GPU-h and an encoder-token cache (~120 GB) or online GRT. Needs Tianshu's consent (hooking GRT internals), 25-50 % camera dropout + degradation in training; risk of the same "never switches off" failure.
- Other untried: temporal consistency as reliability (label-free; literature reports +11.9 mAP under 50 % modality drop with a 6-frame memory; SLAM poses exist for every frame); cross-modal agreement as free supervision for the gate; learned speed input (ceiling ~3 %); LISA / K-Radar as extra judges; changing the deliverable to a calibrated per-cell free-space confidence map.
- Constraints: one shared A6000; anything > 1 GPU-h needs Po-Lin's OK; Po-Lin has 3-6 h / week, Claude executes. Dates: 10/26 report to Matt and Oshkosh (Gate 1), 11/9 Gate 2 (method of the paper), 11/20 progress oral, 11/23 tables, 12/7 final; 11/30-12/7 collides with other coursework. Rig day the week of 10/19 (real radar capture possible: radome blockage, stops). Circularity risk: radar degradations and the entropy flag both come from our own simulator.
- Rules: no training single-sensor models on degraded data; Hahner never tuned to; simulators are judges; non-commercial code stays out of the Oshkosh deliverable; the classical radar chain belongs to another course.

STAKES: The method chapter of the paper (RA-L; ICCV only if a method clearly beats the residual head by 1/15); the 11/20 oral and the 12/7 deliverable; a budget of ~55-100 GPU-h over five weeks, so at most one or two serious bets; Po-Lin's requirement that the method be defensible as fusion rather than a rule; the relationship with Tianshu (hooking GRT) and with Oshkosh (reliability layer).

OPTIONS: (a) Override selector: paired CIs + a third fold (~10-12 GPU-h), optionally the soft student (~10 GPU-h). (b) GRT decoder fusion adapter: level B first (~10-20 GPU-h), level A after (20-40 GPU-h). (c) Other: temporal consistency, agreement supervision, per-cell oracle bound, confidence-map deliverable, real captures as judges.

PRIOR: none (first council run on this project).

BIAS FLAGS (signals, not verdicts):
- Confirmation bias: (b) gets a mechanism story plus GRADE's 30 %; (a) gets "post-hoc, no CIs"; Po-Lin was already "told" what the evidence favours. Reframe: write each option's kill criterion before ranking them.
- Anchoring: GRADE's 30 % (end-to-end trained, smoke only) is the sole effect size quoted for (b). Reframe: estimate the night-S3 gain a frozen-GRT zero-init adapter can plausibly give.
- Planning fallacy: costs in GPU-h only; Tianshu's consent, a 120 GB cache on a small disk, GRT-internals debugging, and 3-6 h/week are unpriced. Reframe: estimate wall-clock to a Gate-2 table (11/9), not GPU-hours.
- Narrative fallacy: eight distinct failures folded into one cause ("BCE never rewards fallback"). Reframe: treat that as a hypothesis to test, not the premise selecting the next method.
- Status quo: claims and bars stay fixed after 8/9 failures; changing the deliverable sits last under (c). Reframe: ask whether the bar, not the method, should change.


## Anonymization map (peer review)

{"A": "expansionist", "B": "first_principles", "C": "executor", "D": "outsider", "E": "red_team"}

## ADVISOR RESPONSES (de-anonymized)

### Red team
**Attacking the path with momentum: (b) GRT decoder fusion.** (a) is the fallback it would displace, and its own weakness is noted under 3.

**1. THE FAILURE MODE**
Dated 11/9. Week 1 went to Tianshu's consent and hooking GRT internals; week 2 to discovering the decoder cache exists for fifth only, so ptbreeze needs online GRT, and a disk overrun restarted the pod mid-run. The level-B adapter trains and sharpens bearing on clean and mild rows by a few cm. Night S3 lands at ~0.63: the camera tokens at S3 are confident garbage, and a zero-init adapter trained with BCE has no more reason to zero them than g1 did. Gate 2 shows one fold, one seed, no CI, claim 2 untested because the adapter has no LiDAR path. The paper ships on g1 anyway; five weeks became an appendix.

**2. THE ROOT CAUSE**
Diagnosing night S3 as a representation problem ("late fusion can't un-blur radar") when it is a sign problem: C+R is *worse* than R, so the camera is harmful, not under-used. Earlier injection gives a harmful sensor more surface. GRADE's 30% is in smoke, where the camera still carries signal, a different row.

**3. THE MISSED SIGNAL**
The only two mechanisms that ever passed night S3 are hard switches (physics gate a=u, the override). Nine soft mechanisms, three seeds, all fail that one row. That is a statement about the bar, not the methods: "C+R <= R when C is blind" is only satisfiable by exact fallback, and exact fallback is a switch. Second signal: the override's fifth margin (0.006 m) is a tenth of the seed spread (0.07 m), and the oracle's 0.09 m headroom is unlocated.

**4. THE ALTERNATIVE**
Freeze g1 + override as the Gate 1 method and the Oshkosh reliability layer (the two flags *are* the layer). Week 1 on CPU only: per-cell oracle, per-row map of the 0.09 m, paired CIs across all three traces. Use the rig day for a real blocked radome and stop; the simulator circularity is the reviewer objection no method fixes. Rewrite the night bar as bounded regret with a CI. Then, and only then, (b) at level B with a written kill: night S3 <= 0.55 on fifth or stop.

=== CONFIDENCE ===
confidence: high
assumptions: night-S3 camera tokens are near-uninformative in the simulator; no ptbreeze decoder cache exists; Tianshu's consent is not instant; adapter training uses the same BCE objective.
what_would_change_my_mind: a 2-GPU-h probe showing camera decoder features at night S3 still reduce Chamfer under an oracle gate (i.e., signal exists and only the decision fails); or Tianshu already consenting with a hook in hand.
unknowns: where the oracle's 0.09 m sits by row; whether GRADE's smoke rows included camera-blind frames; actual disk free for a second cache; whether Oshkosh accepts flags as "reliability".

### First principles
REFRAMING A: discard "the paper needs a new mechanism that wins every row" → The finding already exists: nine mechanisms, one shared failure (learned gates never switch a blind sensor off). Paper = diagnosis + measured headroom (per-cell oracle, CPU) + minimal fix (override, now with paired CIs and a third fold) + soft student only if the oracle says per-cell switching matters. A hard override is a gate with a steep sigmoid; it is fusion, and "uncivilised" is aesthetics, not science. ~12-22 GPU-h; a Gate-2 table by 11/9 is realistic.

REFRAMING B: discard "late fusion of probability maps is the right level" → Two blurred maps can be gated, never de-blurred; late fusion has an information ceiling. But the row that fails is night S3, where the camera is blind: there is nothing to inject. (b) attacks smoke/rain, not the failing bar; GRADE's 30 % is smoke, end-to-end trained. (b) is an ICCV stretch bet, justified only if the per-cell oracle shows the late-fusion ceiling binds. Consent, 120 GB on a small disk, GRT internals, 3-6 h/week make a table by 11/9 unlikely.

REFRAMING C: discard "the bar is 16 Chamfer rows" → Oshkosh asked for "perception reliability": a per-cell map that says when fusion is wrong. Claim becomes calibration (does the reliability map flag cells where fusion is worse than radar alone? AUROC/ECE), using g1's gate + entropy as signal. Turns never-switches-off into a measured quantity. Cheap, but a goalpost move 12 days before Gate 1 needs Matt's pre-registration.

STRONGEST: A — serves the real goal (accepted RA-L paper + 12/7 deliverable within budget). It tests the "BCE never rewards fallback" story instead of assuming it, supplies the CIs the current evidence lacks, and the per-cell oracle is the one cheap experiment that decides whether (b) deserves the ICCV stretch. This contradicts the obvious path: (b) cannot fix the row that fails.

RUNNER-UP: C — catches that A still plays by a bar nine methods failed; A's oracle bound feeds C's confidence-map claim directly, so C can be pre-registered on 10/26 as the deliverable framing without abandoning A.

=== CONFIDENCE ===
confidence: medium
assumptions: night-S3 camera is genuinely blind (no exploitable features for an adapter); RA-L accepts diagnosis + minimal-fix with honest CIs; per-cell oracle is computable on CPU from cached logits; override margin on fifth is at worst zero after CIs.
what_would_change_my_mind: per-cell oracle on late fusion sits far above clear-weather C+L+R (ceiling binds → (b) level B becomes the Gate-2 bet); Tianshu consents within a week and the decoder cache covers ptbreeze; camera at night S3 retains signal (headlights, silhouettes) a query-level adapter could use.
unknowns: per-cell oracle value; paired-CI width on fifth; whether Matt accepts a calibration claim; Tianshu's consent timing; whether GRADE's gain survives frozen GRT + zero-init.

### Expansionist
**Reframe first.** The question is posed as "which fusion mechanism next". But nine mechanisms from four families (temperature, entropy cue, supervised map, monotone gate, physics gate, three evidential variants, generative) all failed the *same* sub-bar on the *same* simulator-judged row. When the mechanism varies and the outcome doesn't, the mechanism isn't the variable. The bar and the judge are. The buried last item under (c) is actually the main move.

OPTION X: Night-S3 information audit — upside: M / effort delta: L
CPU, existing outputs. Compare camera-only Chamfer at night S3 against a constant-prior map. If camera carries no information there, then *no* soft fusion can meet "C+R <= R" without switching off, so the bar demands a hard switch by construction. That dissolves the "uncivilised" objection (a switch is the Bayes response to an uninformative sensor) and tells you whether (b) can help at all.

OPTION Y: Replace the night-S3 sub-bar with a reliability-prediction bar — upside: H / effort delta: L
Compute the per-cell oracle (CPU), then score g1's gate as a *predictor* of where fusion hurts (AUROC, calibration). Oshkosh's literal deliverable is "perception reliability", not "beat radar at night". The nine failures become the paper's empirical finding (learned gates don't switch off under blindness; here is a calibrated map that flags it), and the override becomes the map's output rather than a hand rule.

OPTION Z: Rig-day real blockage captures as the Gate-2 judge — upside: H / effort delta: M
Rig day is already scheduled for 10/19. Radome blockage and stops are real, not simulated, so they break the circularity that a reviewer will otherwise use as a kill-shot. Needs GT alignment, no GPU.

DOMINANT: Y, sequenced X (2 days) → Y (by 10/26) → Z (judge for 11/9).

WHY IT DOMINATES THE USER'S OPTIONS: (a) spends 10-20 GPU-h to confirm a 0.006 m margin that is likely inside the CI. (b) spends 10-40 GPU-h plus Tianshu plus 120 GB to attack GRADE's regime (camera fine, radar blurred: smoke), not night S3 (camera blind), and inherits the same BCE that never switches off. Y costs CPU, hits the deliverable wording, and makes the 10/26 report a result instead of a tenth failure. Keep (b) as the ICCV bet only if X shows residual camera signal at night S3.

=== CONFIDENCE ===
confidence: medium
assumptions: Matt and Oshkosh accept a bar change at Gate 1 if it's argued from nine pre-registered failures; the per-cell oracle is computable from cached fifth outputs on CPU; RA-L reviewers value a calibrated reliability map with honest negative results over a marginal Chamfer win.
what_would_change_my_mind: If X shows camera retains real signal at night S3 (camera-only clearly beats a constant prior), then feature-level fusion (b) has a mechanism to use it, and (b) becomes the right bet with Y as the fallback. If Matt rejects any bar change, (a)'s CIs are the cheapest path to a defensible table.
unknowns: whether g1's gate actually ranks per-cell failures well (if AUROC is near 0.5, Y is a negative result too); whether rig-day captures can be ground-truthed in time for 11/9; GRADE's smoke regime vs our smoke rows (if our smoke also blinds camera, (b)'s quoted 30 % doesn't transfer at all).

### Outsider
FIELD: I'm reading this as a clinical-trial statistician on a pharma portfolio committee. Our whole job is deciding which compound gets the next phase after a string of failed endpoints, with pre-registered bars, fixed budgets, and no patience for mechanism stories.

NAIVE READ: Nine treatments, eight missed their pre-registered primary endpoint. One post-hoc subgroup rule "wins" by 0.006 m when the run-to-run noise is 0.07 m. A new mechanism-of-action (b) is proposed with an effect size borrowed from a different trial population (end-to-end training, smoke only). And the lead investigator dislikes the one thing that works because it is not elegant.

BUBBLE SPOTS:
- "Uncivilised" is an aesthetic constraint smuggled in as a scientific one. Every medical device has a hard interlock; nobody calls a dose-stop rule uncivilised. A reviewer cares whether it is pre-specified and replicated, not whether it is soft.
- "Fusion-like method" as a requirement for the paper. Why? Is that the venue's bar or Po-Lin's taste?
- GRADE's 30 % is indication extrapolation. We would discount it by at least half before pricing the trial.
- Seed spread 0.07 m vs. margin 0.006 m means every "pass/fail" here is underpowered. You are reading noise and attributing cause.

CROSS-DOMAIN INSIGHT: Eight failures on one endpoint is a futility signal on the endpoint, not just the compounds. First, do a power calculation: how many seeds/folds does a 0.006 m margin need to be real? If the answer exceeds the budget, the night-S3 bar is not measurable and should be reframed before any new mechanism is funded. Second, treat (a) as the cheap replication cohort it is: pre-specify the override rule and the CI now, run the third fold, and let it kill or confirm itself by 10/26. Fund (b) only off that result. Third, the rig day is your only non-surrogate cohort; the simulator judging a simulator-trained flag is a surrogate endpoint validated on itself, which we would not accept. Mechanism elegance comes after the data say something survives.

=== CONFIDENCE ===
confidence: medium
assumptions: RA-L reviewers reward replicated, pre-specified results over methodological novelty; "defensible as fusion" is Po-Lin's preference rather than a hard venue or sponsor requirement; the GPU budget cannot support both (a) and full (b) with adequate seeds.
what_would_change_my_mind: If RA-L or Matt explicitly requires a learned fusion component for the method chapter, or if the sponsor's "reliability layer" cannot be built from a rule-based override, then (b) becomes mandatory regardless of (a)'s result and the sequencing flips.
unknowns: The variance structure across seeds and folds (is 0.07 m typical or worst-case?); whether Tianshu's consent for (b) is likely and how long it takes; whether the rig day can produce enough frames to serve as an independent judge; what Oshkosh actually means by "perception reliability".

### Executor
**EXECUTOR — what actually happens**

**1. OODA STAGE: Decide, but sliding back into Orient.**
Nine mechanisms observed and oriented; the data already ranks the options (override beats C+R-always on all three traces, oracle 0.550 shows headroom). The question "what to start next" is a Decide question, and that is the right phase. The failure pattern is re-entering Orient with a tenth mechanism instead of Acting on the cheap verification that closes the loop (CIs are CPU, zero GPU, doable today).

**2. RICE** (Reach S=1..XL=4; Impact L=1..H=3; Effort in person-weeks wall-clock incl. Po-Lin, Claude, consent lag, disk):

| Option | Reach | Impact | Conf | Effort | RICE |
|---|---|---|---|---|---|
| c1 Per-cell oracle bound (CPU) | M=2 | M=2 | 90% | 0.2 | **18.0** |
| c3 Real captures on rig day 10/19 as judges | L=3 | H=3 | 55% | 0.75 | **6.6** |
| a1 Override: paired CIs + third fold | L=3 | M=2 | 70% | 1.0 | **4.2** |
| c4 Confidence-map deliverable (ask Oshkosh/Matt) | M=2 | M=2 | 50% | 0.5 | 4.0 |
| a2 Soft student from override teacher | M=2 | M=2 | 40% | 1.5 | 1.1 |
| b-B GRT decoder fusion, level B | L=3 | H=3 | 30% | 3.0 | 0.9 |
| c5 Cross-modal agreement supervision | M=2 | M=2 | 30% | 2.0 | 0.6 |
| c2 Temporal consistency reliability | M=2 | M=2 | 35% | 2.5 | 0.6 |
| b-A GRT level A (120 GB cache) | L=3 | H=3 | 20% | 5.0 | 0.4 |

**What breaks per option:**
- **b-B/b-A**: the failing bar is night S3 (camera blind). Injecting a blind camera into decoder tokens cannot add information; GRADE's 30% is smoke, where C+R already passes. So (b) does not attack the failing row. Plus: Tianshu consent lag (3-7 days unpriced), ptbreeze needs its own 11 GB cache, level A's 120 GB does not fit the pod disk (NFS only, slow). Wall-clock to a Gate-2 table: ~3 weeks for B, >5 for A — A misses 11/9.
- **a1**: CIs are free; the third fold costs a g1 retrain. Risk: fifth margin (0.006) is inside the CI → override is a tie there, win on ptbreeze/third trace only.
- **c3**: hard calendar lock (week of 10/19); needs LiDAR GT during radome-blockage runs or Chamfer is uncomputable.

**Sequence:** 10/14-10/18: c1 + paired CIs (CPU). 10/19 week: rig captures. 10/26 Gate 1 with override + CIs + oracle. 10/28 fork: if CI excludes zero on 2 of 3 traces → a2 (soft student, the "fusion" story); else b-B as the one GPU bet. Start nothing after 11/9.

**3. DATA COMPLETENESS CHECK**
1. Paired-bootstrap CI of override vs C+R-always on fifth — UNKNOWN (CPU, computable today).
2. Tianshu's consent and turnaround for hooking GRT decoder tokens — UNKNOWN.
3. Rig day: LiDAR GT captured alongside radome-blockage runs — UNKNOWN.

STATUS: DRAFT — BLOCKED ON paired CI on fifth; Tianshu consent.

=== CONFIDENCE ===
confidence: medium
assumptions: g1 retrain for a third fold fits in ~10 GPU-h; the 11 GB decoder cache only covers fifth; effort includes email lag and pod-disk limits, not just GPU-h; night S3 is the bar that decides the paper's story.
what_would_change_my_mind: fifth CI excludes zero on all three traces (a1 jumps, skip b entirely); Tianshu replies same-day with a ready hook and a ptbreeze cache (b-B effort halves, RICE ~2); per-cell oracle ≈ frame oracle (a2 loses its point, b-B becomes the only fusion-shaped route).
unknowns: paired CI on fifth; Tianshu consent/turnaround; rig-day LiDAR ground truth availability.


## Peer reviews

## Reviewer 1
1. STRONGEST: C. It is the only response a decision-maker can execute on Monday: dated sequence (CPU oracle + paired CIs by 10/18, rig captures 10/19, Gate 1 on 10/26), a written fork on 10/28 with a decision rule, wall-clock effort that prices Tianshu's lag and the pod disk, and three named blocking unknowns. E's kill criterion for (b) (night S3 <= 0.55 on fifth or stop) and 2-GPU-h signal probe are the best complement.
2. EXPLOITABLE WEAKNESS: C's fork is rigged. "CI excludes zero on 2 of 3 traces" with margins of 0.006/0.017/0.032 m against 0.07 m seed spread will almost certainly fail, so the plan defaults to b-B, which C itself rates 30% confidence, ~3 weeks wall-clock, no ptbreeze cache. The table's confidence numbers (90/55/30%) are invented priors dressed as arithmetic.
3. COLLECTIVE MISS: Claim 2. All five fixate on night S3 (a 0.006 m margin), but the paper's weaker claim is C+L+R never worse than C+R: 9/14 with +0.7 to +1.5 m Hahner failures. No advisor says whether the override's "LiDAR healthy" rule, the oracle, or (b) touches it. A reviewer kills the paper on claim 2, not S3.
4. CONSENSUS STRENGTH: 5. Nobody funds (b) first; the bias flags pre-loaded this verdict; nobody steelmanned (b) with an estimated night-S3 effect or treated "defensible as fusion" as a real constraint.

## Reviewer 2
1. STRONGEST: C. Wall-clock effort including consent lag and disk, a dated sequence with a fork rule on 10/28, three named blockers; surfaces that the 11 GB decoder cache covers fifth only and level A's 120 GB cannot fit the pod disk. E's pre-mortem is the sharpest argument (night S3 is a sign problem, not a representation problem; the adapter has no LiDAR path so claim 2 goes untested).
2. EXPLOITABLE WEAKNESS: C's fork is dead on arrival: the "else" branch sends you to b-B on 10/28, priced at ~3 weeks, landing ~11/18, after Gate 2 and after its own "start nothing after 11/9" rule. The priority scores are gut estimates dressed as arithmetic.
3. COLLECTIVE MISS: Claim 2 (9/14, +0.7 to +1.5 m on Hahner); the override's C+L+R leg has no LiDAR health signal named; nobody said what flags a cluttered LiDAR or whether it inherits never-switches-off.
4. CONSENSUS STRENGTH: 5. The whole consensus hangs on "night-S3 camera is blind," which only A and E propose actually testing.

## Reviewer 3
1. STRONGEST: E. (b)'s mechanism story targets the wrong failure (night S3 is a sign problem: camera harmful); (b) has no LiDAR path so claim 2 goes untested; a written kill plus a 2-GPU-h oracle-gated probe decides (b) cheaply. C's dated fork is runner-up.
2. EXPLOITABLE WEAKNESS: E's case rests on "night-S3 camera tokens are near-uninformative," stated at high confidence but never measured; A's CPU audit is the test E skipped. E's "only hard switches pass night S3" ignores that the physics gate fell to 5/16 on ptbreeze: the switch's entropy signal may itself be simulator circularity, and E proposes shipping it at Gate 1.
3. COLLECTIVE MISS: Claim 2; the override's "C+L+R when LiDAR healthy" clause depends on a LiDAR-health flag nobody defined, priced, or checked against the untouchable judge. Half the paper has no plan.
4. CONSENSUS STRENGTH: 5. Only daylight: A makes the bar change primary. Nobody defended (b).

## Reviewer 4
1. STRONGEST: C. Converts GPU-hours into wall-clock person-weeks, dates every step, states the fork criterion, shows level A cannot make 11/9, lists three unknowns.
2. EXPLOITABLE WEAKNESS: C's "else" branch contradicts itself: it argues b-B does not attack the failing row, then routes to b-B precisely when the override's CI fails. The honest fallback is A's bar change or D's power calculation. RICE figures are invented precision.
3. COLLECTIVE MISS: Claim 2 (9/14, +0.7-1.5 m worst case on Hahner), arguably worse than claim 1's 13/16. Nobody asks whether the override's C+L+R clause fixes Hahner, what LiDAR-health signal it uses, or whether (b) has a LiDAR path.
4. CONSENSUS STRENGTH: 5. The bias flags pre-supplied every critique of (b); E endorsed the consensus instead of attacking it. Nobody made (b)'s best case (widening smoke/rain margins for ICCV); all rest on the untested premise "camera is blind at night S3".

## Reviewer 5
1. STRONGEST: C. Dated calendar with a fork rule, wall-clock pricing (Tianshu lag, no ptbreeze decoder cache, 120 GB does not fit), three blocking unknowns. E's "sign problem, not representation problem" and the 2 GPU-h oracle-gated camera-feature probe are the best single diagnostic; C should have included it.
2. EXPLOITABLE WEAKNESS: C's fork is predetermined: with a 0.006 m margin against 0.07 m seed spread the CI will include zero, so the rule routes to level-B, which C scored 0.9 and argued cannot attack the failing row. Priority numbers unsourced.
3. COLLECTIVE MISS: Claim 2; the Hahner worst case is ten times larger than the night-S3 gap; the override's C+L+R branch has no stated health signal, and Hahner cannot be tuned to, so that branch is unjudged.
4. CONSENSUS STRENGTH: 5. The framing pre-loaded the verdict; a real (b) advocate was missing.

Average consensus strength: 5.0 -> forced debate triggered.


## DEBATE TRANSCRIPT

### Prosecutor
**Sharpest attack: the consensus sequences the test of its only load-bearing premise *after* the decision that premise justifies.** All five reject (b) because "night S3 is camera-blind, so earlier injection cannot help." Unmeasured. The evidence offered is that g1 fails night S3, but g1 is late fusion, so its failure is exactly what (b)'s thesis predicts. The council used late fusion's failure to prove early fusion is pointless. Circular.

Hidden assumptions: the simulator's night S3 actually blinds the camera (nobody checked what the degradation does to edges); "never switches off" is an objective failure rather than a coverage failure that 25-50% camera dropout, new in (b), would fix; "fund (b) afterwards" is real (10/26 to 11/9 is 13 days, Tianshu's consent pending, no ptbreeze cache: dead on arrival).

Worst world: CIs show the 0.006 m override margin is noise; Gate 1 freezes a post-hoc rule Po-Lin won't defend, with claim 2's LiDAR leg undefined; Gate 2 has no method; ICCV dies by default; RA-L reviewers see a data-tuned switch inside the noise on a circular simulator. No method chapter.

Confirming evidence: the camera-only night-S3 Chamfer already sitting in the claim-1 table, which nobody quoted. If it beats a no-camera prior baseline, the camera is not blind and the consensus collapses.

### Defender
**1. CONCEDE.** "Camera-blind" was asserted, not measured. Camera-only night S3 = 1.628 m vs empty map 5.59: the camera carries signal. Also valid: the 0.006 m fifth margin sits inside the 0.07 m seed spread, and "fund (b) after 10/26" leaves 13 days with no ptbreeze cache.

**2. REBUT.** Not blind ≠ useful. Camera night S3 is 3.1x worse than radar (1.628 vs 0.518; bike 2.274 vs 0.660), and clean camera (0.733) already loses to radar. (b)'s adapter must learn to attenuate a 3x-worse input under the same BCE objective that never attenuated it in five late-fusion variants. GRADE does not transfer: GRT+Image beat GRT alone 37% in *clear* too (0.153 vs 0.242), so the gain is end-to-end retraining with camera, not robustness; no night rows.

**3. COUNTER-EVIDENCE.** The override's real signal is not 0.006 m on fifth; it is bike night S3: 0.699 vs g1 1.210, a 0.51 m gain, 7x seed spread. Both night-S3 passers (physics gate 0.511, D 0.577) are hard rules.

**4. REMAINING RISK.** Per-cell oracle unmeasured. If this week's CPU oracle at night S3 lands clearly below the per-frame 0.477, the camera has cell-level signal radar lacks and (b)'s 2 GPU-h probe should run before 10/26, not after. Send Tianshu's letter now; it costs nothing.


## Chairman-Consensus

Council confidence: medium  (1/5 advisors high, 4/5 medium, 0/5 low)
Dominant assumption: the camera is uninformative at night S3, so no earlier injection (b) can fix the failing row and only a hard switch can.
Breakers: (1) the per-cell oracle at night S3 lands clearly below the per-frame oracle (0.477), showing cell-level camera signal radar lacks; (2) Matt or Oshkosh states that the method chapter or the reliability layer must contain a learned fusion component.

## Where the council agrees
- Do not fund (b) first. Its quoted effect (GRADE 30 %) is smoke with end-to-end retraining; it inherits the same BCE objective; Tianshu's consent, the ptbreeze cache and level A's 120 GB are unpriced and cannot make 11/9. (all five)
- The per-cell oracle bound on CPU is the first move; it decides whether per-cell switching matters and whether (b) has anything to attack. (Red Team, First Principles, Expansionist, Executor)
- The override's 0.006 m fifth margin sits inside the 0.07 m seed spread; paired CIs on all three traces are free and must precede any claim. (Red Team, Outsider, Executor, First Principles)
- "Uncivilised" is aesthetics, not science: a hard switch is a steep gate, a medical interlock, the Bayes response to an uninformative sensor. (First Principles, Outsider, Expansionist, Red Team)
- Rig-day real blockage captures are the only non-circular judge; use 10/19. (Red Team, Expansionist, Outsider, Executor)
- Nine failures on one row is a statement about the bar; night S3 should be rewritten as bounded regret or a calibrated reliability map. (Red Team, First Principles, Expansionist, Outsider)

## Where the council clashes
**Change the bar now vs. ship the override under the existing bar.** Expansionist (Y) and First Principles (C) make the reliability-map bar primary; Executor, Outsider and Red Team keep the Chamfer bar and ship override + CIs. The reframers are right that nothing surviving both folds actually meets "C+R <= R at night S3": override is 0.577 vs radar 0.518 on fifth, 0.699 vs 0.660 on bike; the physics gate passes on fifth and collapses to 5/16 on ptbreeze. The shippers are right that a goalpost move twelve days before Gate 1 is only defensible if Matt pre-registers it. More persuasive: both, sequenced. Report the override with CIs against the old bar on 10/26 and propose the rewritten bar in the same report, argued from nine pre-registered failures.

**Is the camera blind at night S3?** The Prosecutor showed the consensus used late fusion's failure to prove early fusion is pointless. The Defender conceded: camera-only night S3 is 1.628 m against 5.59 for an empty map, so signal exists, but it is 3.1x worse than radar. Resolution: Red Team's 2 GPU-h oracle-gated camera-feature probe, run only if the per-cell oracle shows headroom.

**Executor's 10/28 fork.** All five reviewers agree the "else → b-B" branch is dead on arrival (3 weeks lands after Gate 2). The honest fallback when CIs include zero is the bar change, not a tenth mechanism.

## Blind spots
- Claim 2 has no plan. All five reviewers: 9/14 with +0.7 to +1.5 m on Hahner is ten times the night-S3 gap; the override's "C+L+R when LiDAR healthy" clause names no LiDAR-health signal; (b) has no LiDAR path; Hahner cannot be tuned to.
- The override's real evidence is bike night S3 (0.699 vs g1 1.210, 0.51 m, seven times seed spread), not the 0.006 m fifth margin. Lead with it.
- GRADE's 37 % gain in *clear* means its number measures end-to-end camera retraining, not robustness.
- The entropy flag the switch relies on may itself be simulator circularity (physics gate 5/16 on ptbreeze).
- Tianshu's letter is drafted and costs nothing; nobody sent it.

## Recommendation
Start (a) in its cheap form, not (b): this week compute the per-cell oracle and paired CIs on CPU, send Tianshu's letter as a free option, and define the LiDAR-health flag for claim 2 before 10/26. Gate 1 ships g1 + override with CIs as the Oshkosh reliability layer and proposes the night bar rewritten as bounded regret, pre-registered with Matt. Run (b) only as the ICCV bet, and only if the per-cell oracle at night S3 sits clearly below 0.477 and the 2 GPU-h probe shows oracle-gated camera features still cut Chamfer; otherwise spend the remaining GPU on the third fold and the soft student.

## One thing to do first
By 10/16, from the cached fifth logits on CPU (Executor's RICE 18.0, OODA: Decide, stop re-Orienting), compute the per-cell oracle at night S3 and paired-bootstrap CIs of override vs C+R-always on all three traces, reporting the bike night-S3 row first.


## Chairman-Dissent

Council confidence: medium
Dominant assumption: the per-cell oracle on cached fifth logits is computable this week and decides whether the camera carries cell-level signal at night S3 that radar lacks.
Breakers: per-cell oracle ≈ per-frame (0.477) kills (b) outright; Tianshu declining kills it regardless; Matt refusing any bar change leaves the override CI table as the only defensible Gate 2.

## Where the council agrees
Three load-bearing points. (1) Per-cell oracle and paired bootstrap CIs are CPU, free, and gate every GPU decision. (2) Level A cannot make 11/9 (120 GB on a small disk); level B is ~3 weeks wall-clock with consent unasked, so "fund (b) after 10/26" is a schedule kill dressed as sequencing. (3) The 0.006 m fifth margin is inside the 0.07 m seed spread; the override's real evidence is bike night S3 (0.699 vs g1 1.210); simulator-judges-simulator is the reviewer kill-shot only the rig day addresses.

## Where the council clashes
Majority: (b) cannot attack night S3 because the camera is blind. The Prosecutor's dissent at full strength: that premise was never measured, and the inference is circular. Late fusion's failure was used to prove early fusion pointless, which is exactly what (b) predicts. Data: camera-only night S3 is 1.628 vs 5.59 for an empty map, and the per-frame oracle (0.477) beats radar alone (0.518), so some night-S3 frames gain from the camera. "BCE never rewards fallback" is a narrative, not a finding: g1 dropped absent cameras but never a degraded-present one, the regime (b) would train in. And the Red Team's claim that hard switches pass night S3 is false in the table: the override sits at 0.577 on fifth and 0.699 on bike, above radar on both (0.518, 0.660). Only the physics gate passes, and it falls to 5/16 on ptbreeze. Nothing on the table meets the bar as written on both folds.

I still find the Defender more persuasive on (b)'s odds: the camera is 3x worse than radar at night S3, GRADE's gain shows in clear weather too (retraining, not robustness) with no night rows, and a zero-init adapter under the same BCE has no new reason to attenuate. But a wrong rejection reason in the Gate 1 report will be caught.

## Blind spots
Claim 2. Everyone fixated on a 0.006 m margin while the weaker claim sits at 9/14 with +0.7 to +1.5 m Hahner failures, ten times the night-S3 gap. The override's "C+L+R when LiDAR healthy" leg has no defined health signal; (b) has no LiDAR path; Hahner cannot be tuned to, so the flag gets one shot. Nothing on the table touches what a reviewer will kill the paper on. Second: the cheapest test of the BCE hypothesis is not (b) but g1 retrained with degraded-camera dropout (~10 GPU-h, no consent, no GRT internals). If late fusion then switches off, the failure was coverage; if not, (b) inherits it and dies at a tenth of the price.

## Recommendation
The majority's sequence, different fork, two additions. This week, CPU: per-cell oracle by row, paired CIs on all three traces, and a physics-defined LiDAR-health flag (return density, radar agreement) scored once on the 14 claim-2 rows. Today: send Tianshu's letter. Gate 1: g1 + override with CIs as the reliability layer, nine failures as the finding, and a pre-registered bar change (bounded regret with CI, or reliability-map AUROC), argued from the fact that nothing, override included, meets the night-S3 bar on both folds. Fork before 10/26, decided by the per-cell oracle, not the override CI (predetermined to include zero): oracle clearly below 0.477 → run the 2 GPU-h oracle-gated probe on cached decoder tokens, and if signal survives, level B is the Gate 2 bet with the written kill (night S3 ≤ 0.55 on fifth by 11/9). Oracle ≈ 0.477 → drop (b) for good; the fusion chapter becomes g1 with degraded-camera dropout, which doubles as the BCE test. Strike "camera is blind" from the report.

## One thing to do first
Today: per-cell oracle at night S3 on cached fifth logits, and Tianshu's letter.


## Dissent Ledger

- DISSENT PRESERVED: Strike "camera is blind at night S3" from the Gate 1 report; it was never measured, and "BCE never rewards fallback" is narrative, not finding (g1 dropped absent cameras, never degraded-present ones) — Prosecutor. Consensus keeps the unmeasured premise as its Dominant assumption.
- DISSENT PRESERVED: If oracle ≈ 0.477, the fusion chapter becomes g1 retrained with degraded-camera dropout (~10 GPU-h, no consent, no GRT internals), which tests the BCE hypothesis at a tenth of (b)'s price — Dissent chairman. Consensus spends that GPU on the third fold and soft student instead.
- DISSENT PRESERVED: "Fund (b) after 10/26" is a schedule kill dressed as sequencing; fork before 10/26 on the per-cell oracle (the override CI is predetermined to include zero), with a written kill: night S3 ≤ 0.55 on fifth by 11/9 — Executor/Red Team. Consensus names no fork date or kill criterion.
- DISSENT PRESERVED: LiDAR-health flag is physics-defined (return density, radar agreement), scored once on the 14 claim-2 rows, one shot only — Dissent chairman. Consensus says only "define the flag."

NOTE: Headline recommendations agree; the chairmen differ on the oracle≈0.477 fallback and fork timing (bullets 2–3).


## Decision Science

Not run (Standard mode).
