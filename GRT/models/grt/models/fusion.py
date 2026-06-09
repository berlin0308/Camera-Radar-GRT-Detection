"""Multi-modal encoders for radar + lidar (+ camera) fusion."""

import lightning as L
import torch
from beartype.typing import Any, Literal
from jaxtyping import Float
from torch import Tensor, nn

import models
from deepradar import modules


class FusionEncoder(L.LightningModule):
    """Fuse radar, lidar, and optional camera tokens before segmentation decoder."""

    def __init__(
        self,
        dim: int = 512,
        layers: int | None = None,
        fusion_layers: int = 1,
        fusion_mode: Literal["concat", "gated", "cross_attn"] = "concat",
        ff_ratio: float = 4.0,
        head_dim: int = 64,
        dropout: float = 0.1,
        activation: str = "GELU",
        use_radar: bool = True,
        use_lidar: bool = True,
        use_camera: bool = False,
        radar: dict[str, Any] | None = None,
        lidar: dict[str, Any] | None = None,
        camera: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.use_radar = bool(use_radar)
        self.use_lidar = bool(use_lidar)
        self.use_camera = bool(use_camera)
        self.fusion_mode = fusion_mode
        if not (self.use_radar or self.use_lidar or self.use_camera):
            raise ValueError("At least one modality must be enabled.")

        radar = radar or {}
        lidar = lidar or {}
        camera = camera or {}
        radar_args = dict(radar.get("args", {}))
        lidar_args = dict(lidar.get("args", {}))
        camera_args = dict(camera.get("args", {}))
        radar_args.setdefault("dim", dim)
        lidar_args.setdefault("dim", dim)
        camera_args.setdefault("dim", dim)
        if layers is not None:
            radar_args.setdefault("layers", layers)
            lidar_args.setdefault("layers", layers)
            camera_args.setdefault("layers", layers)

        self.radar_enc = (
            getattr(models, radar.get("name", "TransformerEncoder"))(**radar_args)
            if self.use_radar else None
        )
        self.lidar_enc = (
            getattr(models, lidar.get("name", "TransformerEncoder"))(**lidar_args)
            if self.use_lidar else None
        )
        self.camera_enc = (
            getattr(models, camera.get("name", "CameraEncoder"))(**camera_args)
            if self.use_camera else None
        )

        n_head = dim // head_dim
        if fusion_mode == "gated" and self.use_radar and self.use_lidar:
            self.radar_gate = nn.Parameter(torch.zeros(1))
            self.lidar_gate = nn.Parameter(torch.zeros(1))
        else:
            self.radar_gate = None
            self.lidar_gate = None

        if fusion_mode == "gated" and self.use_camera:
            self.camera_gate = nn.Parameter(torch.zeros(1))
        else:
            self.camera_gate = None

        if fusion_mode == "cross_attn" and self.use_radar and self.use_lidar:
            self.cross_attn = nn.MultiheadAttention(
                dim, n_head, dropout=dropout, batch_first=True)
        else:
            self.cross_attn = None

        self.fusion_layers = nn.ModuleList([
            modules.TransformerLayer(
                d_feedforward=int(ff_ratio * dim),
                d_model=dim,
                n_head=n_head,
                dropout=dropout,
                activation=activation,
            )
            for _ in range(max(0, int(fusion_layers)))
        ])

    @staticmethod
    def _last_tensor(
        encoded: Float[Tensor, "n s c"] | list[Float[Tensor, "n s c"]],
    ) -> Float[Tensor, "n s c"]:
        if isinstance(encoded, list):
            return encoded[-1]
        return encoded

    def freeze_lidar(self) -> None:
        if self.lidar_enc is not None:
            self.lidar_enc.freeze()

    def freeze_radar(self) -> None:
        if self.radar_enc is not None:
            self.radar_enc.freeze()

    def freeze_camera(self) -> None:
        if self.camera_enc is not None:
            self.camera_enc.freeze()

    def _apply_gate(self, tensor: Tensor | None, gate: nn.Parameter | None) -> Tensor | None:
        if tensor is None or gate is None:
            return tensor
        return torch.sigmoid(gate) * tensor

    def _fuse_modalities(
        self,
        radar: Tensor | None,
        lidar: Tensor | None,
        camera: Tensor | None,
    ) -> Tensor:
        parts = [t for t in (radar, lidar, camera) if t is not None]
        if len(parts) == 1:
            return parts[0]

        radar = self._apply_gate(radar, self.radar_gate)
        lidar = self._apply_gate(lidar, self.lidar_gate)
        camera = self._apply_gate(camera, self.camera_gate)

        if (
            self.fusion_mode == "cross_attn"
            and self.cross_attn is not None
            and radar is not None
            and lidar is not None
        ):
            attn_out, _ = self.cross_attn(lidar, radar, radar, need_weights=False)
            fused_parts = [lidar + attn_out]
            if camera is not None:
                fused_parts.append(camera)
            if radar is not None:
                fused_parts.append(radar)
            return torch.cat(fused_parts, dim=1)

        return torch.cat(parts, dim=1)

    def encode_batch(self, batch: dict[str, Tensor]) -> Float[Tensor, "n s c"]:
        radar: Tensor | None = None
        lidar: Tensor | None = None
        camera: Tensor | None = None
        if self.use_radar:
            if "radar" not in batch:
                raise KeyError("FusionEncoder expects batch['radar'] when use_radar=True")
            radar = self._last_tensor(self.radar_enc(batch["radar"]))
        if self.use_lidar:
            if "lidar" not in batch:
                raise KeyError("FusionEncoder expects batch['lidar'] when use_lidar=True")
            lidar = self._last_tensor(self.lidar_enc(batch["lidar"]))
        if self.use_camera:
            if "camera" not in batch:
                raise KeyError("FusionEncoder expects batch['camera'] when use_camera=True")
            camera = self._last_tensor(self.camera_enc(batch["camera"]))

        fused = self._fuse_modalities(radar, lidar, camera)
        for layer in self.fusion_layers:
            fused = layer(fused)
        return fused

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError("FusionEncoder requires encode_batch(batch).")
