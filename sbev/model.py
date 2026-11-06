"""Simple-BEV's Segnet, unmodified, on our single fisheye camera and polar grid (docs/designs/simple-bev-baseline.md, "What runs").

The only geometric change is the projection: `CylVox.unproject_image_to_mem` stands in for Simple-BEV's `Vox_util.unproject_image_to_mem`, with
the same call, the same `grid_sample`, validity mask and zero fill, but a voxel centre samples camnet's cylindrical image at its azimuth and
elevation instead of through a pinhole matrix. Extrinsics are ASSUMED identity (camera at the LiDAR origin, axes aligned). Radar enters
through Segnet's own paths (protocol v4): GRT as one [0, 1] map (non-metaradar), CFAR as 16 meta channels (metaradar; 4 filled, see sbev/radar_meta.py), or no radar
(camera only); output logits are resampled to the polar FOV columns.
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO = Path(__file__).resolve().parents[1]
SBEV = REPO / "third_party/simple_bev"

N_AZ, N_RNG = 1024, 256
RES = 0.08737720774357578           # range bin (m), = scoreboard.defs.RES
AZ_DEG = np.linspace(-90.0, 90.0, N_AZ)
_FOV = yaml.safe_load(open(REPO / "configs/fov.yaml"))
FOV_DEG = (float(_FOV["az_min"]), float(_FOV["az_max"]))
FOV_COLS = np.flatnonzero((AZ_DEG >= FOV_DEG[0]) & (AZ_DEG <= FOV_DEG[1]))
EL_DEG = (-30.0, 30.0)               # camnet's cylinder (camnet/data.py EL)
IMG = (240, 448)                     # camnet's cylindrical image, H x W
UPSAMPLE = 2                         # Simple-BEV's res_scale=2 analogue: 480 x 896 into the encoder

# BEV grid in the LiDAR frame, Simple-BEV axes: X right, Y down, Z forward. Edges in metres. Y: 1.2 m above to 1.2 m below the LiDAR, around
# the GT's height band (z -0.3...0.6 m, GRT/nrdk/grt/config/transforms/lidar2d.yaml) and down to the ground (LiDAR 1.00 / 1.12 m up).
XB, YB, ZB = (-19.2, 19.2), (-1.2, 1.2), (0.0, 22.4)
X, Y, Z = 384, 8, 224


def _import_segnet():
    """Import Segnet from the vendored tree. Its module imports efficientnet_pytorch for encoders we never build, so a stub stands in."""
    if "efficientnet_pytorch" not in sys.modules:
        stub = types.ModuleType("efficientnet_pytorch")

        class EfficientNet:  # noqa: D401
            @staticmethod
            def from_pretrained(*a, **k):
                raise RuntimeError("EfficientNet encoders are not used by this adapter")

        stub.EfficientNet = EfficientNet
        sys.modules["efficientnet_pytorch"] = stub
    if str(SBEV) not in sys.path:
        sys.path.insert(0, str(SBEV))
    import nets.segnet as segnet  # noqa: PLC0415
    import utils.basic  # noqa: PLC0415  (Simple-BEV's utils)
    segnet.np = FLIPS
    return segnet.Segnet, utils.basic


class _FlipDraws:
    """Stands in for numpy inside nets/segnet.py, whose only use of it is three np.random.choice([0, 1], B) draws per training forward:
    image flip, BEV left-right flip, BEV front-back flip, in that order. Draws come from a generator seeded by the caller (reproducible),
    and the front-back flip is always off: on a 0-22.4 m forward grid it swaps near and far range (it is a symmetry only on nuScenes'
    +-50 m grid). Everything else passes through to numpy."""

    def __init__(self) -> None:
        self.rng, self.calls = None, 0
        self.random = self

    def arm(self, rng: np.random.Generator) -> None:
        self.rng, self.calls = rng, 0

    def choice(self, a, size):
        assert list(a) == [0, 1] and self.rng is not None, "unexpected np.random use in Segnet"
        self.calls += 1
        if self.calls == 3:
            return np.zeros(size, dtype=int)
        return self.rng.integers(0, 2, size)

    def __getattr__(self, name):
        return getattr(np, name)


FLIPS = _FlipDraws()


def voxel_centres() -> torch.Tensor:
    """[Z*Y*X, 3] voxel centres (x right, y down, z forward), flattened in (Z, Y, X) order as Segnet's tensors."""
    def c(b, n):
        e = np.linspace(b[0], b[1], n + 1)
        return (e[:-1] + e[1:]) / 2
    z, y, x = np.meshgrid(c(ZB, Z), c(YB, Y), c(XB, X), indexing="ij")
    return torch.from_numpy(np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32))


def az_el_to_pixel(xyz: torch.Tensor, img_hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Camera-frame points -> (u, v) in the encoder's input image (the cylinder upsampled by UPSAMPLE), pixel-centre convention.
    Column j of camnet's cylinder looks at linspace(FOV)[j], row i at linspace(+30, -30)[i] (bev/camera_geometry.cylinder_maps)."""
    x, y, z = xyz.unbind(-1)
    az = torch.rad2deg(torch.atan2(x, z))
    el = torch.rad2deg(torch.atan2(-y, torch.hypot(x, z)))
    h0, w0 = IMG
    u0 = (az - FOV_DEG[0]) / (FOV_DEG[1] - FOV_DEG[0]) * (w0 - 1)
    v0 = (EL_DEG[1] - el) / (EL_DEG[1] - EL_DEG[0]) * (h0 - 1)
    s_h, s_w = img_hw[0] / h0, img_hw[1] / w0     # bilinear upsampling, align_corners=False: centre j -> s (j + 0.5) - 0.5
    return s_w * (u0 + 0.5) - 0.5, s_h * (v0 + 0.5) - 0.5


class CylVox:
    """Stand-in for Simple-BEV's Vox_util in Segnet.forward: only `unproject_image_to_mem` is called there."""

    def __init__(self, img_hw: tuple[int, int]) -> None:
        self.img_hw = img_hw
        self.xyz = voxel_centres()
        self._, self.basic = _import_segnet()
        self.keep = None    # [B] 0 / 1 per sample: 0 = this sample's camera is absent (its lifted features are zero, as a camera that sees nothing)

    def unproject_image_to_mem(self, rgb_camB, pixB_T_camA, camB_T_camA, Z_, Y_, X_, assert_cube=False, xyz_camA=None):
        """Same as utils/vox.py:291 after the projection: pixel coordinates scaled to the feature map as Segnet's scale_intrinsics does,
        valid = inside the image (half-pixel margin) and in front of the camera, grid_sample with align_corners=False, zero outside.
        pixB_T_camA is not used: the projection is cylindrical. camB_T_camA must be identity (ASSUMED extrinsics)."""
        assert (Z_, Y_, X_) == (Z, Y, X)
        eye = torch.eye(4, device=camB_T_camA.device, dtype=camB_T_camA.dtype)
        assert torch.allclose(camB_T_camA, eye.expand_as(camB_T_camA)), "extrinsics are assumed identity"
        B, C, H, W = rgb_camB.shape
        xyz = self.xyz.to(rgb_camB.device)
        u, v = az_el_to_pixel(xyz, self.img_hw)
        x, y = u * (W / self.img_hw[1]), v * (H / self.img_hw[0])   # Segnet: featpix = scale_intrinsics(pix, Wf / W, Hf / H)
        valid = (x > -0.5) & (x < W - 0.5) & (y > -0.5) & (y < H - 0.5) & (xyz[:, 2] > 0)
        gy, gx = self.basic.normalize_grid2d(y, x, H, W)
        grid = torch.stack([gx, gy, torch.zeros_like(gx)], -1).reshape(1, Z, Y, X, 3).expand(B, -1, -1, -1, -1)
        values = F.grid_sample(rgb_camB.unsqueeze(2), grid.to(rgb_camB.dtype), align_corners=False)
        out = values.reshape(B, C, Z, Y, X) * valid.reshape(1, 1, Z, Y, X).to(values.dtype)
        if self.keep is not None:
            out = out * self.keep.to(out.device, out.dtype).reshape(B, 1, 1, 1, 1)
        return out


def _polar_centres(cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x (right), z (forward) of polar cell centres [len(cols), N_RNG]: range bin j covers [j, j + 1) * RES (bev/cfar_to_bev.to_bev)."""
    az = np.deg2rad(AZ_DEG[cols])[:, None]
    r = (np.arange(N_RNG) + 0.5)[None] * RES
    return r * np.sin(az), r * np.cos(az)


def cart_grid_for_polar() -> torch.Tensor:
    """grid_sample grid [1, n_fov, N_RNG, 2] that reads a [B, 1, Z, X] Cartesian map at the polar FOV cell centres (align_corners=True)."""
    x, z = _polar_centres(FOV_COLS)
    ix = (x - XB[0]) / ((XB[1] - XB[0]) / X) - 0.5
    iz = (z - ZB[0]) / ((ZB[1] - ZB[0]) / Z) - 0.5
    g = np.stack([ix / (X - 1) * 2 - 1, iz / (Z - 1) * 2 - 1], -1)
    return torch.from_numpy(g[None].astype(np.float32))


def polar_grid_for_cart() -> torch.Tensor:
    """grid_sample grid [1, Z, X, 2] that reads a [B, 1, N_AZ, N_RNG] polar map at the Cartesian cell centres (align_corners=True)."""
    e = lambda b, n: (np.linspace(b[0], b[1], n + 1)[:-1] + np.linspace(b[0], b[1], n + 1)[1:]) / 2  # noqa: E731
    z, x = np.meshgrid(e(ZB, Z), e(XB, X), indexing="ij")
    ia = (np.rad2deg(np.arctan2(x, z)) + 90.0) / 180.0 * (N_AZ - 1)
    ir = np.hypot(x, z) / RES - 0.5
    g = np.stack([ir / (N_RNG - 1) * 2 - 1, ia / (N_AZ - 1) * 2 - 1], -1)
    return torch.from_numpy(g[None].astype(np.float32))


def polar_to_cart_index() -> torch.Tensor:
    """Cartesian cell (flat Z * X index) of every polar cell centre [N_AZ * N_RNG]; Z * X where the centre is off the grid."""
    x, z = _polar_centres(np.arange(N_AZ))
    ix = np.floor((x - XB[0]) / ((XB[1] - XB[0]) / X)).astype(np.int64)
    iz = np.floor((z - ZB[0]) / ((ZB[1] - ZB[0]) / Z)).astype(np.int64)
    ok = (ix >= 0) & (ix < X) & (iz >= 0) & (iz < Z)
    return torch.from_numpy(np.where(ok, iz * X + ix, Z * X).reshape(-1))


class RadarToCart(torch.nn.Module):
    """GRT's [B, N_AZ, N_RNG] probability map in [0, 1] -> [B, 1, Z, X], bilinear from polar to the Cartesian grid."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("grid", polar_grid_for_cart(), persistent=False)

    def forward(self, polar: torch.Tensor) -> torch.Tensor:
        return F.grid_sample(polar[:, None].float(), self.grid.expand(polar.shape[0], -1, -1, -1), align_corners=True)


META_CH, META_Y = 16, 4      # Segnet's metaradar path has 16 feature channels; our CFAR meta fills the first 4. Points sit in height bin 4 (just below the sensor plane)


class SimpleBEVOcc(torch.nn.Module):
    """Simple-BEV's Segnet on uint8 cylindrical images [B, 3, 240, 448] -> logits on the polar FOV columns [B, 638, 256].

    radar = "none": camera only (use_radar=False). "grt": `radar` is GRT's probability map [B, 1024, 256] in [0, 1] (non-meta path). "cfar": `radar` is the
    voxelised meta input [B, 4, Z, X] of sbev/radar_meta.py (metaradar path). keep_cam / keep_rad [B] (0 / 1) mark an absent modality per sample (zero features / empty radar)."""

    def __init__(self, radar: str) -> None:
        super().__init__()
        assert radar in ("none", "grt", "cfar")
        Segnet, _ = _import_segnet()
        self.kind = radar
        self.net = Segnet(Z, Y, X, vox_util=None, use_radar=radar != "none", use_metaradar=radar == "cfar", do_rgbcompress=True,
                          rand_flip=True, latent_dim=128, encoder_type="res101")
        self.img_hw = (IMG[0] * UPSAMPLE, IMG[1] * UPSAMPLE)
        self.vox = CylVox(self.img_hw)
        self.grt = RadarToCart() if radar == "grt" else None
        self.register_buffer("out_grid", cart_grid_for_polar(), persistent=False)

    def forward(self, img: torch.Tensor, radar: torch.Tensor | None = None, flip_rng: np.random.Generator | None = None,
                keep_cam: torch.Tensor | None = None, keep_rad: torch.Tensor | None = None) -> torch.Tensor:
        """flip_rng: in training, the seeded generator of this batch's flips (image and BEV left-right; never front-back)."""
        B = img.shape[0]
        self.net.rand_flip = self.training           # Simple-BEV trains with rand_flip and evaluates without
        if self.training:
            assert flip_rng is not None, "training needs a seeded flip generator"
            FLIPS.arm(flip_rng)
        rgb = img.float() / 255.0 - 0.5              # train_nuscenes.run_model: images in -0.5..0.5
        rgb = F.interpolate(rgb, size=self.img_hw, mode="bilinear", align_corners=False)
        eye = torch.eye(4, device=img.device).expand(B, 1, 4, 4)
        self.vox.keep = keep_cam
        rad = None
        if self.kind == "grt":
            rad = torch.zeros(B, 1, Z, Y, X, device=img.device)
            rad[:, :, :, 0] = self.grt(radar)        # Segnet sums over Y and clamps to [0, 1]: the map passes unchanged
        elif self.kind == "cfar":
            rad = torch.zeros(B, META_CH, Z, Y, X, device=img.device)
            rad[:, :radar.shape[1], :, META_Y] = radar.float()
        if rad is not None and keep_rad is not None:
            rad = rad * keep_rad.to(rad.device, rad.dtype).reshape(B, 1, 1, 1, 1)
        _, _, seg, _, _ = self.net(rgb[:, None], eye, eye, self.vox, rad)
        out = F.grid_sample(seg.float(), self.out_grid.expand(B, -1, -1, -1), align_corners=True, padding_mode="border")
        return out[:, 0]
