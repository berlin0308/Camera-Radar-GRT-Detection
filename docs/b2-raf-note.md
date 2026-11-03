# B2 recipe note — RAF (Reliability-Aware Fusion), arXiv 2607.04587 (Park, Jeong, Yoon; ECCV 2026)

Read 10/09 from the arXiv HTML (Phase 1b S0.5). What the paper does, in ten lines, and how `pp_b2_raf` maps it onto
our BEV occupancy task. B2 is the second owed "learned reliability" baseline next to B1 (STF measurement entropy).

1. Task: 3D detection from camera + LiDAR + 4D radar on K-Radar / VoD; LiDAR–radar backbone frozen, a camera branch
   is added and fused in BEV.
2. Reliability map R ∈ [0, 1], **per pixel of the camera feature map** ([1, H_feat, W_feat]), from a small CNN
   (3×3 conv + BN + ReLU, 1×1 conv + sigmoid) on the camera features.
3. Gating before the view transform: F_gated = F_cam ⊙ (α + (1 − α) R), α = 0.2 (α = 0 hard gating, 1 none).
4. Supervision of R is **direct**, not only through the detection loss: pseudo labels from the cosine similarity
   between projected LiDAR–radar voxel features and camera pixel features (MLP projectors, C_latent = 128), trained
   with image-level cleanliness labels Clean / Noisy / Mixed (sequence-level weather annotation of K-Radar).
5. Loss: L_total = L_det + β L_sim + γ L_rel, β = γ = 0.25; L_sim = BCE(voxel–pixel similarity, image-level label),
   L_rel = BCE(R, pseudo label) only where voxels project.
6. Training data: mixed weather (21 clean, 9 noisy, 28 mixed sequences); no sensor dropout.
7. Camera backbone Swin-T + GeneralizedLSSFPN. Code public.
8. What the method needs that we have: a camera stream, a frozen non-camera reference (GRT radar + LiDAR BEV),
   weather labels per sequence (our scenario = level), a fusion point in BEV.
9. What it needs that we do not have: image-space features (our camera model already outputs polar BEV logits), and
   LiDAR–radar voxel features (we fuse BEV probability maps). The faithful port therefore moves the reliability map
   to the camera's BEV output.

## `pp_b2_raf` on our recipe (Stage 1, 10 GPU-h)

- Inputs: the base 7 channels (no measured availability: B2 must learn its own).
- Reliability head: 2-layer conv on the camera BEV logit map → R [1, az, rng] in [0, 1]; gate the camera channel
  F_C ⊙ (0.2 + 0.8 R) before the U-Net (same U-Net as B1-mix, trained on the S2–S3 mix, sensor dropout as the
  recipe).
- Direct supervision (their point): pseudo label = agreement between the camera map and the frozen non-camera
  reference (radar prob ⊕ LiDAR occupancy, thresholded at the validation thresholds) per cell; weighted by the
  scenario label (clean → 1, degraded camera scenario → agreement); L = BCE_occ + 0.25 BCE(R, pseudo).
- Reported like B1: claim-1 rows, C+L+R rows, Hahner and GRADE checks (R vs real-smoke density: does the learned
  camera reliability track it?).
- Not ported: image-space features, frozen detector backbones, the similarity projectors (no voxel features here);
  stated in the paper's baseline paragraph.

Implemented 10/09 as `fusion/model.py::RafFusion` (α = 0.2, γ = 0.25, reference = radar > τ_R or LiDAR occupied; no scenario label), queued as `pp_b2_raf`.
