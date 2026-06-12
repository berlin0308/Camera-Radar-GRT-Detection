"""Optional BEV spatial feature alignment (Cosmos dual-augment views)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialBEVAlignProjector(nn.Module):
    """GAP on spatial_features_2d then MLP -> vector for cosine alignment."""

    def __init__(self, in_channels: int, proj_dim: int = 128):
        super().__init__()
        hid = max(proj_dim, min(in_channels, 256))
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, hid),
            nn.ReLU(inplace=True),
            nn.Linear(hid, proj_dim),
        )

    def forward(self, spatial_features_2d: torch.Tensor) -> torch.Tensor:
        return self.net(spatial_features_2d)


def bev_align_cosine_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    z1 = F.normalize(z1, dim=-1, eps=1e-6)
    z2 = F.normalize(z2, dim=-1, eps=1e-6)
    return (1.0 - (z1 * z2).sum(dim=-1)).mean()


def bev_align_infonce_loss(
    z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Symmetric NT-Xent / InfoNCE with in-batch negatives.

    Returns:
        loss, pos_sim_mean, neg_sim_mean
    """
    if z1.ndim != 2 or z2.ndim != 2:
        raise ValueError("z1/z2 must be 2D tensors [B, D]")
    if z1.shape != z2.shape:
        raise ValueError("z1 and z2 must have the same shape")
    bsz = z1.shape[0]
    if bsz < 2:
        # No negatives in-batch for B=1.
        loss = bev_align_cosine_loss(z1, z2)
        one = torch.ones([], device=z1.device, dtype=z1.dtype)
        return loss, one, one

    z = torch.cat([z1, z2], dim=0)
    z = F.normalize(z, dim=-1, eps=1e-6)
    sim = z @ z.t()
    sim = sim / float(temperature)

    n = sim.shape[0]
    eye = torch.eye(n, device=sim.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)

    pos_index = (torch.arange(n, device=sim.device) + bsz) % n
    loss = F.cross_entropy(sim, pos_index)

    with torch.no_grad():
        sim_raw = (z @ z.t()).detach()
        pos_sim = sim_raw[torch.arange(n, device=sim.device), pos_index].mean()
        neg_mask = ~eye
        neg_mask[torch.arange(n, device=sim.device), pos_index] = False
        neg_sim = sim_raw[neg_mask].mean()
    return loss, pos_sim, neg_sim
