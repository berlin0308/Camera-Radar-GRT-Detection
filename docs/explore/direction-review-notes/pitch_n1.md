# Pitch for the candidate direction N1 (written by the reviewer; a proposal, nothing has been run)

Working title: "Does LiDAR supervision teach a radar model LiDAR's blind spots? A visibility-aware evaluation of learned and classical single-chip radar."

## Claim to test (two-sided)
On handheld / bike data from a single-chip 77 GHz radar (TI AWR1843, about 14 degrees azimuth resolution, 8.7 cm range resolution, 22 m), consider places that are physically occupied but hidden from the LiDAR in the current frame. Does a radar model trained to imitate single-frame LiDAR occupancy (GRT, ICCV 2025) respond there less than un-learned representations of the same raw capture (a CFAR point cloud, a range-azimuth energy map), and do its frozen decoder tokens still carry the information that its occupancy output drops?

## Why it might be new
- Kung and Lin (RA-L 2022) state the hypothesis ("the network inclines to only detect the first measurement along the range axis"; the "penetrating capability of radar might be corrupted by direct radar-to-lidar training") with figures only, on a spinning radar.
- Sebastian and Maehlisch (RA-L 2026) define a metric for predicted-occupied cells in LiDAR-unobservable regions from a single-frame ray-cast mask; their non-learned baseline responds more there (0.17) than their learned model (0.11), and they count that as hallucination, because a single frame gives no reference for what is really there.
- Occupancy benchmarks in vision (Occ3D, SemanticKITTI-style) aggregate LiDAR over time and compute visibility, but none reports a separate score for "occupied in the aggregate, occluded now", and none is about radar.
- A literature search found no paper that builds a time-aggregated, visibility-aware LiDAR reference to score learned against classical radar in occluded regions. The GRT paper trains on single-frame LiDAR and mentions occlusion once, in the abstract ("robust to occlusions").

## Method
1. Reference: for each scored frame, aggregate the LiDAR of neighbouring frames (seconds before and after) into the current frame with the dataset's SLAM poses; keep static structure (points that persist across viewpoints); ray-cast from the current LiDAR pose to label each BEV cell as visible-occupied, hidden-occupied (occupied in the aggregate, occluded now), hidden-free, visible-free or unknown. For people, use existing tracked boxes that are visible before and after a gap.
2. Score: for each radar representation (GRT occupancy probability, GRT frozen tokens via a linear probe, CFAR points, range-azimuth energy) the response at hidden-occupied cells against range-matched hidden-free cells (AUC and recall at a fixed false-alarm rate), by range and by occluder type, with a paired block bootstrap; the same for the camera+radar fusion outputs.
3. Controls: multipath and ghost returns (response at hidden-free cells directly behind large reflectors), radar angular blur (dilated references), pose error (re-identification of visible static structure), and glass (LiDAR passes through it, radar reflects from it).

## Assets it reuses
LiDAR, radar and SLAM poses for every trace; cached GRT maps, CFAR points, range-azimuth maps and decoder tokens for three development locations (about 135 minutes); an existing probe that found radar energy at objects whose LiDAR points fall outside GRT's training band (AUC 0.81 for GRT, 0.75 for CFAR for pedestrians; 0.85 and 0.68 for vehicles), with GRT's response mostly below its own threshold.

## Cost
CPU only; about one to two weeks of agent work and 3 to 5 owner-hours; no new labels; no GPU except an optional 1 GPU-hour probe.

## First experiment and kill condition
Static structure only, one location: hidden-occupied versus hidden-free response for the four representations. Kill: if no representation exceeds AUC 0.55 at hidden-occupied cells, or if fewer than about 2 % of occupied cells are hidden-occupied (too little to measure), stop and report one paragraph.

## What the paper would say
Either "LiDAR supervision removes radar's response behind occluders, and the information survives in the tokens" or "at this radar's resolution, nothing responds behind occluders, so single-frame LiDAR is a sufficient reference for single-chip radar". Venue: a section of the capstone's analysis paper, or a short paper of its own (CVPR 2027 workshop, early March 2027; RA-L).
