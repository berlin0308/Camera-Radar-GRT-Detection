# Council answers, anonymised for blind review (five advisors answered independently; labels A–E are shuffled)

The question: given the evidence and constraints in the context packet, what should this capstone commit to between now and 12/7 and for its paper? (A) the primary reported result; (B) which of N0–N5 to add and when (N0 add nothing; N1 visibility-aware reference for LiDAR blind spots; N2 GRT token column; N3 cost framing; N4 indoor split; N5 VLM-audited pseudo-GT note); (C) which paper for which venue.

---

## Answer A

Fundamentals. Near-VRU evidence is about 195 encounters over three locations; seed spread (0.05–0.08 AP) is at or above the 0.05 margin with one seed on two folds; D1 returns NOT DECIDED with p ≥ 0.75 for any true delta from 0.00 to +0.10, so the verdict's output is predictable before the GPU-hours are spent and carries almost no information. The two columns differ in four things at once (learned vs classical, 1 frame vs 5 sweeps, occupancy-only vs power + Doppler, 86 % of fusion training frames in-sample for GRT), so no D1 outcome can be attributed to "learned". A learned front end adds a LiDAR-shaped prior, not measurement; a prior helps when the camera is missing and hurts when the radar's own signal is corrupted, which predicts the per-condition sign pattern; a clean-trained fusion net has no reliability signal, which predicts "follows the failing sensor". The binding resource is owner hours (roughly 10–20 before 12/7), not GPU.

(A) Amend once, now, while no fusion AP exists. Primary: pooled paired ΔAP (GRT − CFAR) per condition, CI resampled by encounter, seed spread reported beside it, no verdict. Headline: fusion follows the failing sensor, measured against the best single sensor. D1–D3 stay in a table as registered. Keep one equal-frame row, drop the other KILL-only controls. The PASS/KILL control asymmetry and the 11/12 simulator edit are fatal to a verdict but only disclosed limitations for an estimate.

(B) Before 11/20: N0. Before 12/7: N2 only, after the core columns, one fold, exploratory; only a gain beyond seed spread counts. N3: framing text, not a direction. N5: a methods paragraph. N1: after graduation, as the core of a second paper if one is ever written. N4: never.

(C) One descriptive effect-size paper scoped to handheld single-chip radar, framed as "when is the learned raw-I/Q path worth its cost". The data is already egocentric; driving is the borrowed frame; keep it for the sponsor deliverables only. Venue: RA-L (rolling). Not an 8-page archival workshop paper: it blocks a later version and does not meet his plan's top-venue bar.

Inversions. If "GRT vs CFAR is the most valuable question" is false: the valuable question is conditional value plus interface, which is (A) + N2. If "a workshop paper helps later goals" is false: the letter is the asset, not the venue; a rigorous estimate plus "the value sits in the tokens" serves the advisor better than a fragile PASS or a KILL; ask his venue preference on 11/16. If "more GPU-hours will resolve it" is false: spend spare GPU on second seeds, not controls.

Disagreement with the framing: A, B and C are one decision (what this sample can identify); additions are priced in GPU-hours when owner verification hours are the limit. Confidence: A high, B medium, C medium on shape and low on venue. Would change if the first AP shows pooled |Δ| well beyond 0.12 with the same sign on all folds, if a second seed shows spread far below 0.05, if N2 shows no gain, or if the advisor prefers a workshop.

---

## Answer B

(A) Headline: "the combined system follows the failing sensor"; it is the only result that repeats across recordings. Report learned-versus-classical as estimates with ranges, labelled exploratory, no verdict. Cancel the pass/fail run: it is expected to return "undecided" and its reference labels are unfinished and partly produced by the things being judged; in my field that trial is stopped for futility before it starts.

(B) Do N3 now as writing only (it holds only if the power and bandwidth numbers are measured or cited, not asserted); run N2 in week 1 with the computing freed by cancelling the pass/fail run (it is not a new question; it gives the expensive arm a fair dose, the first objection its builder will raise); park N1 as future work (an eleventh question, however cheap).

(C) A short, openly exploratory workshop paper for people who build low-power sensing systems; make the advisor a co-author; present it as a cautionary evaluation plus a cost ledger, not a contest with a winner.

What looks strange: ten "pre-registered" plans on the same three recordings is not pre-registration; the test data is used up, so nothing run on it now is confirmatory; say so in the paper and most of the problem goes away. The removed note is the most dangerous item, far more than a weak result: a post-hoc change favouring the letter-writer's model, with the disclosure deleted, reads as misconduct in hindsight even if innocent; restore it and show both settings. Everyone treats computing as the limit; the real limits are his 12–24 remaining hours and the advisor's goodwill. Nobody mentions asking the advisor; show him the results this week, before choosing a framing. Three recordings means n = 3; ranges computed over frames within them will look tighter than they are. One night and one day recording disagreeing is two anecdotes, not validation. Graduation and paper submission are being treated as one deadline.

Would want to know: has the advisor seen the results and is he a co-author; is there a venue deadline inside the four weeks; are power and bandwidth figures measured; how large was the effect of the changed simulation setting; who limited the learned model to one channel and why; how independent are the recordings; how many distinct pedestrians; can "follows the failing sensor" be shown without the disputed labels; does the course require a verdict. Confidence: A about 80 %, B about 60 % (N2 versus nothing is close), C about 65 %.

---

## Answer C

Pre-mortem: v5 returned NOT DECIDED, an 11th protocol followed, 12/7 shipped a poster of caveats, and the paper was never submitted because its only driver became a full-time CTO.

Attacking the strongest part (the effect-size paper headlined "fusion follows the failing sensor"): the finding is already published in general; the evidence here is simulation plus one real night capture; the radar simulator was edited after the rain rows were seen and no simulator is validated against real rain; so it is a replication resting on the project's least defensible instrument. The pooled half-width (about 0.022) is a data-resampling interval; with seed spread 0.05–0.08 and one seed on two folds it is falsely precise unless seed variance is in it.

(A) Something else: leave D1's text untouched (re-registering is churn #11); say at the oral, before any AP exists, that it will most likely return NOT DECIDED; report GRT − CFAR as an estimate whose interval includes training-seed variance; treat "fusion follows the failing sensor" as a secondary replication; do not open the final folds before 12/7 (labels are not frozen and they are the only uncontaminated asset).

(B) N0 through 12/7. After 12/7: N2 only, with at least two seeds, because one 13 GPU-h run is uninterpretable when seed spread ≥ margin. N3: a discussion paragraph, never a contribution (no embedded measurement exists). N1: only if the advisor adopts it. N4, N5: never.

(C) No archival commitment now. Decide after one final-fold opening: if the seed-inclusive interval excludes zero, write the 8-page workshop paper; otherwise a 4-page non-archival note, then stop. Frame it as handheld single-chip sensing, not adverse-weather driving.

Inversions. If the workshop paper does not serve later goals (likely: his plan says the PhD door needs a top-venue paper, and the Media Lab groups are not driving groups): optimise for the letter — fewest claims, cleanest repo, nothing the advisor must defend. If more GPU will not resolve it: move GPU-hours from scoring variants to seeds on all three folds. If additions are not affordable: agent throughput is not scarce, owner judgment is, and every addition spends it.

Most likely failure: NOT DECIDED, another reframing, no submitted paper. Most costly failure: an archival verdict on the letter-writer's own model from a comparison confounded both ways; either verdict is attackable and the cost lands on the letter.

Framing rejected: it merges the 12/7 deliverable with a paper due months later; all four headline options were chosen after seeing the dev data; it never asks what the advisor wants, or what gets registered against the final folds, which is the real decision. Confidence: medium. Would change if first AP deltas are about 0.12 or larger and consistent across folds and seeds, if the advisor commits to championing a specific 8-page claim, or if more seeds show spread well below 0.05.

---

## Answer D

(A) Amend v5's reporting only, now, before any fusion AP exists: the primary result becomes the pooled GRT − CFAR AP with a CI and no verdict; D1–D3 stay in a table as registered; the headline is "fusion follows the failing sensor". Runs are unchanged.

(B) Add nothing before 11/20. Add N3 before 12/7 (0 GPU-h; it is the poster narrative). Add N2 before 12/7 only if core finishes by 11/24. Run N1 as a January go/no-go spike. Fold N5 into a methods subsection. N4 never.

(C) One descriptive effect-size paper scoped to the handheld single-chip regime, with N3 as the discussion. Target a CVPR 2027 workshop, picked when the list appears 12/22–23; fall back to IROS (3/1) or RA-L.

Plan. Within 48 h (0 GPU-h): freeze detection labels (committed hash); commit the amendment; queue core with the two-seed fold first; build the 11/16 deck from the five replicated findings plus the power calculation; ask the advisor whether he will co-author a paper whose GRT − CFAR result may be near zero. Fail test: labels not frozen by 11/17 → AP leaves the 12/7 deliverable and the Chamfer findings carry it. By 11/20 (52 GPU-h): two-seed fold, both columns (4 runs, lands 11/19–20 at best); the oral stands with zero new numbers; any AP is a "preliminary" backup slide. By 12/7 (65 + 52 + 13 GPU-h): rest of core, then second seeds on the other two folds, then N2 if there is slack; content freeze 12/3; final folds stay closed; pass = all three folds scored on frozen labels, pooled delta and CI reported whatever the sign. By 3/1 (about 150 GPU-h): remaining controls detached during travel; rain rows under both simulator versions; N1 spike (CPU); draft to advisor 2/1; final folds opened once after the analysis code is frozen; keep N1 only if the occluded-region difference has a CI excluding zero on at least 2 folds.

Cannot be executed: any oral claim that depends on new AP; all 267 GPU-h plus the deliverables before 12/7 (no rerun margin while labels are unfrozen); N1 or N4 before graduation (agents can build them but the owner cannot verify them in the hours he has).

Inversions. If more GPU will not resolve it: equal-frame controls are required only for a KILL verdict, so buy seeds first and controls last. If the workshop paper does not help later goals: drop to N0, post a 4-page non-archival or arXiv version, and spend the Dec–Feb hours on the egocentric work itself.

Disagreement with the framing: A's options are not exclusive (one table and one sentence); the binding constraints are owner-hours and the label freeze, not GPU-hours; the cheapest test of the biggest uncertainty is one question to the advisor on 11/16. Confidence: A high, B medium, C low to medium until the advisor answers and the workshop list is out. Would change A if the two-seed fold shows a paired delta of about +0.12 AP or more, or −0.02 or less, on both seeds.

---

## Answer E

What I dispute in the question: it prices additions in GPU-hours, but the scarce resource is owner decisions (ten protocols in 26 days suggests agents generate options faster than he can adjudicate). "GRT versus CFAR" presumes a winner; the replicated evidence is an interaction (the winner depends on which sensor fails), confounded by the interface.

(A) Something else: a regime map, no verdict. Headline "fusion follows the failing sensor", shown as camera-degraded versus radar-degraded conditions with pooled GRT − CFAR deltas and CIs; D1–D3 in a table as registered. Re-register now: no fusion AP exists yet, so the sign pattern becomes a real prediction on an unseen metric. Spend the single-use final folds on that.

(B) Before 11/20: N0, present the replicated findings. Before 12/7: N3 (framing, no GPU) plus N2 as one exploratory column (13 GPU-h, one fold); N2 follows the probe result and is the only addition that could move the answer in favour of the advisor's model. After graduation: N1, once the advisor has reacted; it is the most novel, but it argues his model inherits LiDAR's blind spots, and dynamic objects invite churn. Never as separate work: N4, and N5 (appendix only).

(C) One paper: "when is a learned raw-I/Q radar path worth its cost on a handheld device". Drop the driving framing for the paper (the data is handheld and bike; this scope is more honest and matches his research identity); the sponsor keeps the driving framing in the 12/7 poster. Venue: submit ≤ 4 pages to a CVPR 2027 workshop (over 4 pages blocks a later version) and send the full version to RA-L (rolling; both precedents for N1 appeared there).

Inversions. If the workshop paper does not serve later goals (his plan says the PhD route needs a top-venue first-author paper, and a workshop is not one): its job is the letter and the portfolio; optimise what the advisor sees — a frozen protocol, honest CIs, one constructive finding about his model (N2). If additions are unaffordable: keep only N3; it needs one decision and no runs.

Unlisted moves. (1) A wet-radome capture: a fair-weather capture with a wet film on the radome gives a real radar-degraded row with clean LiDAR; it mirrors the real night capture and bypasses the simulator that was edited after results were seen; costs owner rig time. (2) Duty-cycle curve: report the N3 policy as accuracy versus the share of frames sent down the raw-I/Q path; no watt measurement needed.

Best upside-per-hour: N3 with the duty-cycle curve. No GPU, no new protocol; it turns a mixed result into a design rule and makes the capstone the first entry in his own portfolio. Confidence: medium on A and B, low on C. Would change if the advisor wants the verdict or the driving framing, if datasheet costs rule out the GRT path at any duty cycle, if N2 shows no gain, or if he will have no hours for RA-L revisions (then an 8-page archival workshop paper, and stop).
