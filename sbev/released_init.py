# NOT FOR THE OSHKOSH DELIVERABLE: loads Simple-BEV weights trained on nuScenes (CC BY-NC-SA 4.0 terms)
"""Init from Simple-BEV's released camera-only nuScenes checkpoint (protocol v4, docs/experiments.md "Checkpoint rule", the same for every column).

Loaded: every tensor of the image encoder and of the BEV decoder and its heads, and the three loss weights, from the camera-only release
(`rgb12_model-000025000.pth`, sha256 below; trained on nuScenes). Re-initialised: the radar branch (none exists in the camera-only release) and `bev_compressor`,
the one layer whose input channels differ between columns. READING of the protocol line "load the camera encoder, re-initialise the radar and LiDAR branches and the
compressor": the decoder only reads the compressor's 128-channel output, so its shapes never differ and it is loaded (every column alike). A run that uses this is
nc_derived: nuScenes' terms are non-commercial, so, as rule 11 does for CC BY-NC code, it stays out of the Oshkosh deliverable.
"""
from pathlib import Path

import torch

from sbev.model import SimpleBEVOcc

CHECKPOINT = "checkpoints/simple_bev/rgb12_model-000025000.pth"      # under $IQ1M_DATA
CHECKPOINT_SHA256 = "ccaaf31b7590b73c55d67de0e70c1b99f705bedc2f773cb7124fd0344892749e"   # 8x5_5e-4_rgb12_22:43:46/model-000025000.pth
REINIT_PREFIX = ("bev_compressor",)


def load_checkpoint(model: SimpleBEVOcc, ckpt: Path) -> dict:
    from scoreboard.store import sha256_file
    if sha256_file(ckpt) != CHECKPOINT_SHA256:
        raise SystemExit(f"{ckpt}: not the released camera-only checkpoint")
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    own = model.net.state_dict()
    loaded, reinit = [], []
    for k, v in own.items():
        if k.startswith(REINIT_PREFIX) or k not in sd or sd[k].shape != v.shape:
            reinit.append(k)
        else:
            own[k] = sd[k]
            loaded.append(k)
    model.net.load_state_dict(own)
    unused = sorted(set(sd) - set(own))
    assert not unused and all(k.startswith(REINIT_PREFIX) for k in reinit), (unused, reinit)
    return {"checkpoint": str(ckpt), "sha256": CHECKPOINT_SHA256, "loaded_tensors": len(loaded), "reinitialised": reinit}
