# Attack memo against the current paper pitch (fresh-context hostile reviewer, 2026-11-12)

## Rejection memo
Recommend reject. The single headline quantity, D1 = AP(C+R-GRT) − AP(C+R-CFAR), cannot be read as "learned versus classical radar front end" under either sign, and the design cannot resolve it anyway.

The ground truth is circular: GRT is a radar-to-LiDAR regressor supervised by this rig's Ouster, det-v1 boxes are proposed from that same LiDAR, and about 86 % of fusion-training frames lie on traces GRT itself was trained on. The GRT column trains on an in-sample LiDAR surrogate and is scored on LiDAR agreement; the CFAR column is not. The columns also differ at once in Doppler, power, density and temporal context (5 sweeps versus 1), and the authors' own probe shows the 1-channel occupancy interface discards over half of GRT's pedestrian signal (0.21 versus 0.47 TPR). The instrument is itself broken: fusion loses to its best single sensor in 8–12 of 21 rows. Neither a win nor a loss is attributable.

Statistically, one seed, CI half-widths (0.033–0.061) the size of the 0.05 margin, 28 encounters in the smallest fold, and a conjunction over three folds and four scoring variants make "unresolved" the expected outcome.

Finally, this is protocol v5, adopted after every v4 claim died on the same folds, with ground truth unfrozen, zero AP numbers, and GRT's senior author as advisor. Handheld rig, one city, single-chip radar, simulated weather: nothing transfers to driving.

## Atomic rejection points
1. LiDAR circularity. GRT is LiDAR-supervised on this rig's Ouster, det-v1 boxes come from two LiDAR-based teachers, and the heads are trained on VoxelNeXt boxes (one of the two GT sources), so AP rewards the radar input that most resembles LiDAR and scores anything LiDAR missed but CFAR saw as a false positive.
2. In-sample leakage. About 86 % of the ~43.7k fusion-training frames are on traces GRT was trained on, so the GRT channel is in-sample at training time and out-of-sample at test (the scored folds are held out from GRT).
3. The contrast is not the one claimed. C+R-CFAR carries power and Doppler over 5 ego-compensated sweeps while C+R-GRT is a 1-channel, 1-frame occupancy map that the linear probe shows discards most pedestrian information (0.21 versus 0.47 TPR at 1 % FPR), and the equal-frame control has been scored on one fold only.
4. The statistics cannot deliver a verdict. With proxy half-widths 0.061 / 0.035 / 0.033 against a 0.05 margin, D1 fires only if the observed delta is ≥ 0.08–0.11 (PASS) or below about −0.01 / +0.015 / +0.017 (KILL) on every fold and scoring variant, and the bootstrap omits seed variance, which (0.026 m) already exceeded the clean Chamfer delta on two of three folds.
5. The pre-registration is cosmetic and the lab has a stake. Protocol v5 is "provisional", adopted after all three v4 claims were KILL on the same folds, with det-v1 not frozen, four scoring variants, a D2 threshold (≥ 3 of 5 families) equal to the number of families already seen to favour GRT (night, smoke, snow), an extra veto that applies only to KILL, and an advisor who is GRT's senior author.
6. The fusion network is not a valid instrument. Fusion is worse than its best single sensor in 8–12 of 21 rows, and the radar ordering flips between real day (CFAR better by 0.20 m) and the single real night capture (GRT better by 0.58 m) although darkness does not change radar, so the delta reflects how a clean-only-trained Simple-BEV handles a failing camera.
7. No external validity, thin novelty. Handheld and bike traces in one city in fair-weather daylight, one single-chip AWR1843, unvalidated simulated weather and one real night capture, while raw-radar-versus-point-cloud fusion has already been studied on automotive-grade data.
