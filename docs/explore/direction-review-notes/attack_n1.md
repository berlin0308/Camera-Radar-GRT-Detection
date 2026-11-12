# Attack memo against direction N1 (fresh-context hostile reviewer, 2026-11-13; predictions from geometry, nothing measured)

## Rejection memo
This study cannot yield an interpretable result in either direction. With eight virtual azimuth channels (about 14 degrees), the cross-range cell is 2.5 m at 10 m and 5 m at 20 m. A person, a pole or an end-on car subtends less than one beamwidth, so the shadow behind it is unresolved: energy at hidden-occupied cells is line-of-sight return from flanking structure, spread by the mainlobe and its roughly -13 dB sidelobes. Occupancy is spatially autocorrelated (a hidden wall segment continues a visible wall), so any blurred representation (CFAR, range-azimuth energy) clears AUC 0.55 with zero propagation behind the occluder, and a LiDAR-sharpened output clears it by less. The headline "LiDAR supervision removes radar's response behind occluders" is thus predicted by the point-spread function alone. Occluders wide enough to shadow the whole mainlobe are walls and vehicle sides, opaque at 77 GHz; what survives there is multipath, which the controls count only in free cells. The aggregated reference adds selection bias: cells revealed within seconds lie at occlusion edges, where sensor parallax and over-the-top elevation paths give direct visibility. The token probe will learn layout priors. The pilot (GRT AUC 0.81, CFAR 0.75) already points the wrong way under the chosen metric. The negative outcome is textbook physics; the positive one is an artefact; with one model, three locations and no remedy, neither is a paper.

## Atomic points
1. Score: matching on range alone leaves hidden-occupied cells closer to visible structure than hidden-free cells, so a 14-degree point-spread function gives above-chance AUC with nothing propagating behind the occluder.
2. Multipath: ghosts measured at hidden-free cells give a base rate but cannot attribute energy at a hidden-occupied cell to penetration, diffraction, under-vehicle bounce or a ghost; "penetrating capability" does not transfer to occluders opaque at 77 GHz.
3. Reference: ray-casting per BEV cell from the LiDAR pose ignores the radar's own phase centre and wide elevation beam; aggregation over seconds labels only cells near occlusion edges.
4. Scope: occluder type, glass and people need labels the assets do not contain; this contradicts "no new labels".
5. Metric: AUC and recall at fixed false-alarm are threshold-free and cannot detect "response below its own threshold"; the pilot already shows GRT above CFAR, so "suppression" may be a calibration shift.
6. Tokens: a probe trained on hidden-occupied labels from the same three locations can learn scene layout.
7. Kill condition: AUC 0.55 is passable by artefact; the negative conclusion is a non sequitur from one radar and three locations; the positive one restates Sebastian and Maehlisch's 0.17 vs 0.11.

## Cheapest defusal (all CPU, about two weeks, unless noted)
1. A point-spread null: blur the single-frame visible LiDAR occupancy with the radar's range-azimuth response, score it as a fifth representation, report only AUC in excess of it; match controls on polar distance to the nearest visible-occupied cell.
2. Restrict to occluders subtending 2 to 3 beamwidths; report response against angular depth into the shadow; rename the claim "non-line-of-sight response". Separating multipath from penetration: doubtful in two weeks.
3. Ray-cast in 3D from the radar's phase centre; hand-audit 50 hidden-occupied cells against camera frames (2 to 3 owner-hours).
4. Drop glass, people and occluder type from the first version.
5. Report recall at each representation's deployed threshold; recalibrate GRT on visible cells; if the gap closes, call it calibration.
6. Run the probe on no-radar features and on tokens from a mismatched frame, leave-one-location-out; claim only the excess.
7. Register the effect as excess AUC over the point-spread null, bootstrap over occlusion events; add one consequence (does the visibility-aware reference change the learned-vs-classical ranking?).

## The version the attacker would accept
A static-only measurement note asking whether a visibility-aware aggregated reference changes the verdict: wide occluders, 3D visibility from the radar's phase centre, the point-spread null, event-level bootstrap, leave-one-location-out. Worth a workshop paper if, at all three locations, either (a) at least 20 to 30 % of the classical baseline's "false positives" under single-frame LiDAR are occupied in the aggregate and this shrinks or flips the learned-vs-classical gap, or (b) raw radar shows excess AUC of about 0.05 or more over the null at one beamwidth or more into the shadow while GRT's output does not and the no-radar probe fails to match the token probe.
