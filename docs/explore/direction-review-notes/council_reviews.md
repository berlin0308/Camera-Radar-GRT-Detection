# Council: blind peer reviews (reviewers saw answers A to E without role names)

Key (revealed after review): A = First Principles, B = Outsider, C = Contrarian, D = Executor, E = Explorer.

## Reviewer 1

Ranking: 1. C (the only answer to attack the consensus headline and the pooled CI; soundest on seeds; weakest at producing a paper). 2. A (best mechanism: a learned front end adds a LiDAR-shaped prior, not measurement; encounter-level resampling; thin on venue). 3. D (the only executable plan; takes the packet's conclusion unexamined). 4. E (most inventive; least costed). 5. B (best on integrity and n = 3; its plan contradicts itself).

Strongest point: C — the pooled half-width (about 0.022) leaves out training-seed variance (0.05 to 0.08), so the majority's primary estimate is falsely precise.

Blind spot each: A — a one-fold, one-seed N2 cannot pass its own "beyond seed spread" test. B — cancels the run yet still reports AP estimates; N2 in week 1 runs on unfrozen labels. C — "8 pages if the interval excludes zero" brings back a verdict gate and publication bias. D — about 150 GPU-h through 3/1 assumes server access after 12/16. E — stakes the single-use final folds on a simulator edited after results, at unknown power, and adds rig time while calling owner hours the limit.

What all five missed: switching to an estimate adds no information (two seeds on every fold still leave a seed-inclusive pooled half-width of roughly 0.05 to 0.08, the size of the margin; rough calculation). The 86 % overlap has a direction: the fusion network trains on in-sample GRT outputs and is tested on held-out ones, so it may over-trust GRT, which alone could produce "fusion worse than its best sensor"; checkable on CPU. Unused literature: EchoFusion's sign flip; two 2026 papers that make a near-zero delta the expected result; the exact gaps the packet names. Seed variance of detection AP is essentially unreported and the project has measured it. Unasked: encounter counts on the final folds; the sponsor's say over dropping the driving frame. N1 is the only addition that tests the LiDAR-bounded ground truth itself.

Unexamined assumption: that the fusion network is a neutral instrument; headline and delta both rest on one clean-trained recipe.

Real clashes: (1) amend now (A, D, E) vs leave untouched (C) vs cancel (B); (2) N2 before 12/7 (A, B, E; D if core finishes by 11/24) vs after with two seeds (C); (3) RA-L (A, E) vs workshop (B, D).

Calls: (A) majority right on form, wrong on what is primary: lead with the regime contrast against the best single sensor; clean delta AP as a secondary, seed-inclusive estimate; restore the deleted note and show both simulator versions. (B) C on design, D on order: second seeds first, N2 only with two seeds, N3 as text. (C) no archival commitment before the advisor answers and the Dec 22-23 list is out; then default to the 4-page route.

## Reviewer 2 (stance: empirical-ML researcher, workshop area chair)

Ranking: 1. C (attacks the consensus headline and the false precision of the pooled CI; flaw: letting the final-fold result choose the paper format is a forking path). 2. D (most finishable; little insight; its CI still omits seed variance). 3. A (best account of why; mechanism asserted, not tested; RA-L is the venue least likely to get finished). 4. B (best integrity point; cancelling the run removes the AP columns its own estimates and N2 need). 5. E (most inventive, least sound; its "unseen metric" comes from frames and models already seen; adds a capture and two papers).

Strongest point: B's call to restore the deleted simulator disclosure and report rain under both versions: cheap, independent of every other choice, and the only item that gets worse with time.

Weakest shared claim: "Headline: fusion follows the failing sensor" (A, B, D, E). C's objection is unanswered: it is published in general, and here it rests on an edited simulator plus one night capture.

What all five missed: nobody priced the estimate. Assuming a per-column seed SD of 0.04 to 0.06 (read from the stated spread), the pooled delta-AP half-width with the planned seeds is about 0.06 to 0.09, not 0.022; with three seeds per column per fold (18 runs, about 234 GPU-h) about 0.04 to 0.06. Swapping verdict for estimate changes the label, not the information. Direction of the 86 % overlap: the fusion network trained on an unrealistically accurate GRT channel and will over-trust it at test; that would handicap GRT and could itself cause the headline; N2's tokens inherit it. No blinding, although several reframings followed a seen number.

Most at risk under the majority: N2 on one fold before 12/7: one run with seed spread at or above the effect, an adapter that adds capacity, and a result everyone wants because it favours the advisor's model. A positive number will be believed and will become protocol 11.

Disagreements: (1) amend now, as a dated append-only addendum with D1 to D3 verbatim, fixing the estimator, a seed-inclusive interval and the seed count; flip if any fusion AP, even from a debug run, has already been looked at. (2) N2 later, with two seeds; flip if the two-seed fold shows a seed SD of delta-AP at or below about 0.02. (3) No venue commitment until the advisor answers; if he is neutral, default to one 8-page archival paper, because a second version will not get written; flip if someone in the advisor's lab commits to carry RA-L revisions.

Next 48 hours: score GRT's own occupancy against LiDAR on fusion-training traces versus dev-fold traces (CPU only, existing caches). A large gap means the GRT column was trained on optimistic inputs; it belongs on an 11/20 slide and changes how every GRT number is read.
