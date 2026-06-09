"""Point-cloud radar encoder for CA-CFAR detections."""

import lightning as L
import torch
from beartype.typing import Literal, Optional, Sequence
from jaxtyping import Float
from torch import Tensor, nn

from deepradar import modules


class PointRadarEncoder(L.LightningModule):
    """Encode sparse CFAR point clouds for segmentation decoders.

    Input points are (rng, az, el, intensity) per detection, padded to
    max_points. Matches video.py / video_compat.cfar_points convention.

    Args:
        layers: number of transformer layers over point tokens.
        dim: hidden dimension (must match decoder dim).
        max_points: padded point count per frame.
        feat_dim: input feature size per point (default 4).
        ff_ratio: feedforward expansion ratio.
        head_dim: attention head dimension.
        dropout: dropout during training.
        activation: activation name for transformer layers.
    """

    def __init__(
        self,
        layers: int = 4,
        dim: int = 512,
        max_points: int = 256,
        feat_dim: int = 4,
        ff_ratio: float = 4.0,
        head_dim: int = 64,
        dropout: float = 0.1,
        activation: str = "GELU",
        dec_layers: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        self.max_points = int(max_points)
        self.feat_dim = int(feat_dim)
        self.dec_layers = dec_layers

        self.input_proj = nn.Linear(self.feat_dim, dim)
        self.coord_proj = nn.Linear(3, dim)
        self.readout = modules.Readout(d_model=dim)

        n_head = dim // head_dim
        self.layers = nn.ModuleList([
            modules.TransformerLayer(
                d_feedforward=int(ff_ratio * dim),
                d_model=dim,
                n_head=n_head,
                dropout=dropout,
                activation=activation,
            )
            for _ in range(layers)])

    def freeze(self) -> None:
        """Freeze all parameters (staged fusion training)."""
        for param in self.parameters():
            param.requires_grad = False

    def forward(
        self, x: Float[Tensor, "n p f"] | Float[Tensor, "n t p f"]
    ) -> Float[Tensor, "n s c"] | list[Float[Tensor, "n s c"]]:
        """Encode point cloud batch.

        Args:
            x: (batch, max_points, feat_dim) or (batch, time, max_points, feat).

        Returns:
            Token sequence including readout, shape (batch, points+1, dim).
        """
        if x.ndim == 4:
            n, t, p, f = x.shape
            x = x.reshape(n * t, p, f)

        if x.shape[-1] != self.feat_dim:
            raise ValueError(
                f"Expected feat_dim={self.feat_dim}, got {x.shape[-1]}")

        coords = x[..., :3]
        feats = x[..., : self.feat_dim]
        valid = (feats.abs().sum(dim=-1) > 0).unsqueeze(-1)
        embedded = self.input_proj(feats) + self.coord_proj(coords)
        embedded = embedded * valid

        tokens = self.readout(embedded)
        out: Tensor = tokens
        if self.dec_layers is None:
            for layer in self.layers:
                out = layer(out)
            return out

        outputs: list[Tensor] = []
        for i, layer in enumerate(self.layers):
            out = layer(out)
            if i in self.dec_layers:
                outputs.append(out)
        return outputs
