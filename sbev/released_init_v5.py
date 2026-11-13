# NOT FOR THE OSHKOSH DELIVERABLE: loads Simple-BEV weights trained on nuScenes (CC BY-NC-SA 4.0 terms)
"""Protocol v5 init (docs/designs/v5-detection-first.md section 3.1): Track A's loader (sbev/released_init.py, unchanged and not called, because its assert
allows only `bev_compressor` to be re-initialised), with the re-initialised set extended by the widened final segmentation conv.

Loaded from the same released camera-only nuScenes checkpoint (same file, same sha256): the image encoder, the BEV decoder, the centre and offset heads and the
segmentation head except its last conv. Re-initialised: the radar branch (absent from the camera-only release), `bev_compressor` (input channels differ between
columns), `decoder.segmentation_head.<last>` (3 output channels, not 1), and the three loss log-variances ce_weight, center_weight and offset_weight, which keep
Segnet's constructor value 0: configs/v5_detection.yaml `network.loss.log_variance_init: 0` ("all log-variances start at 0"). This differs from Track A, whose
loader takes them from the release (ce -0.689, centre -4.281, offset 1.091). The new `mask_weight` sits outside `net` and starts at 0 too. A run that uses this
is nc_derived (rule 11 by analogy).
"""
from pathlib import Path

import torch

from sbev.released_init import CHECKPOINT, CHECKPOINT_SHA256, REINIT_PREFIX  # noqa: F401  (the same release as Track A)


LOG_VARIANCES = ("ce_weight", "center_weight", "offset_weight")       # configs/v5_detection.yaml log_variance_init: 0


def reinit_prefixes(model) -> tuple:
    last = len(model.net.decoder.segmentation_head) - 1
    return REINIT_PREFIX + (f"decoder.segmentation_head.{last}.",) + LOG_VARIANCES


def load_checkpoint_v5(model, ckpt: Path) -> dict:
    from scoreboard.store import sha256_file
    if sha256_file(ckpt) != CHECKPOINT_SHA256:
        raise SystemExit(f"{ckpt}: not the released camera-only checkpoint")
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    return load_state_v5(model, sd)


def load_state_v5(model, sd: dict) -> dict:
    """Copy every tensor of `sd` into model.net except the re-initialised ones; refuse a mismatch outside them."""
    prefixes = reinit_prefixes(model)
    own = model.net.state_dict()
    loaded, reinit = [], []
    for k, v in own.items():
        if k.startswith(prefixes) or k not in sd or sd[k].shape != v.shape:
            reinit.append(k)
        else:
            own[k] = sd[k]
            loaded.append(k)
    model.net.load_state_dict(own)
    assert all(float(getattr(model.net, k)) == 0.0 for k in LOG_VARIANCES), "log-variances must start at 0"
    unused = sorted(set(sd) - set(own))
    assert not unused and all(k.startswith(prefixes) for k in reinit), (unused, [k for k in reinit if not k.startswith(prefixes)])
    return {"checkpoint": CHECKPOINT, "sha256": CHECKPOINT_SHA256, "loaded_tensors": len(loaded), "reinitialised": reinit}
