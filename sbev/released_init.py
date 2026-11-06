# NOT FOR THE OSHKOSH DELIVERABLE: loads Simple-BEV weights trained on nuScenes (CC BY-NC-SA 4.0 data)
"""Init from Simple-BEV's released camera + radar checkpoint (docs/designs/simple-bev-baseline.md, "Init"). Runs that use it are marked
nc_derived: nuScenes' terms are non-commercial, so, as rule 11 does for CC BY-NC code, they stay out of the Oshkosh deliverable.

Every tensor of the same shape is loaded; bev_compressor's camera input channels (the first 128 * Y of its input, same Y = 8 as theirs) come
from it, its radar channel keeps PyTorch's init (theirs had 16 * Y metaradar channels).
"""
from pathlib import Path

import torch

from sbev.model import Y, SimpleBEVOcc

CHECKPOINT_SHA256 = "a08475daf65f50e8df84a69a8372c626191bba4437133413b069f5aed4f03bad"   # 8x5_5e-4_rad25_18:55:34/model-000025000.pth


def load_released(model: SimpleBEVOcc, ckpt: Path) -> dict:
    from scoreboard.store import sha256_file
    if sha256_file(ckpt) != CHECKPOINT_SHA256:
        raise SystemExit(f"{ckpt}: not the released rad25 checkpoint")
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    own = model.net.state_dict()
    loaded, partial, skipped = [], [], []
    for k, v in own.items():
        if k not in sd:
            skipped.append(k)
        elif sd[k].shape == v.shape:
            own[k] = sd[k]
            loaded.append(k)
        elif k == "bev_compressor.0.weight":
            n = 128 * Y
            assert v.shape[1] == n + 1 and sd[k].shape[1] == n + 16 * Y, (v.shape, sd[k].shape)
            w = v.clone()
            w[:, :n] = sd[k][:, :n]
            own[k] = w
            partial.append(k)
        else:
            skipped.append(k)
    model.net.load_state_dict(own)
    return {"checkpoint": str(ckpt), "sha256": CHECKPOINT_SHA256, "loaded": len(loaded), "partial": partial, "skipped": skipped, "unused": sorted(set(sd) - set(own))}
