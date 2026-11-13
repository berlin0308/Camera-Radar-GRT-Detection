# Vendored: Simple-BEV

- Source: https://github.com/aharley/simple_bev
- Commit: be46f0ef71960c233341852f3d9bc3677558ab6d (2022-10-11)
- Licence: MIT (`LICENSE`, unchanged)
- Copied on 2026-11-07 for the external-baseline pilot (`docs/designs/simple-bev-baseline.md`). No file here is modified; the adapter is `sbev/`.
- Weights are not vendored. The camera + radar checkpoint `8x5_5e-4_rad25_18:55:34/model-000025000.pth` (sha256 a08475daf65f50e8df84a69a8372c626191bba4437133413b069f5aed4f03bad), from `get_rad_model.sh`, lives under `$IQ1M_DATA/checkpoints/simple_bev/`. The camera-only link in `get_rgb_model.sh` returned an HTML page on 2026-11-07.
