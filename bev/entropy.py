"""Local Shannon entropy of an 8-bit measurement image, one value per column (B1 baseline, 10/08).

Seeing Through Fog (Bijelic et al., CVPR 2020) steers its fusion by the local entropy of each sensor's 8-bit
measurement stream: Shannon entropy of the 256-bin histogram in 16 x 16 windows. Our fusion runs on the polar BEV
grid, which shares only the azimuth with a camera or LiDAR image, so the block entropies of each block column are
averaged over the block rows: one value per image column, in bits (0 .. 8). Used by bev/camera_quality.py --entropy
(camera image) and bev/lidar_observability.py --entropy (range image); the radar's is computed in the model
(fusion/model.py::EntropyFusion) from GRT's 8-bit probability map.

  python bev/entropy.py      # self-check
"""
import numpy as np

BLOCK = 16
SCALE = 32.0  # bits -> uint8 caches (8 bits -> 255 after clipping)


def column_entropy(img: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """uint8 [..., H, W] -> float32 [..., W]: entropy (bits) of each column's block column, averaged over the
    full blocks; columns past the last full block take its value, rows past the last full block are ignored."""
    *lead, h, w = img.shape
    nh, nw = h // block, w // block
    b = img[..., :nh * block, :nw * block].reshape(*lead, nh, block, nw, block)
    flat = np.moveaxis(b, -3, -2).reshape(-1, block * block).astype(np.int64)
    nb = len(flat)
    counts = np.bincount((flat + 256 * np.arange(nb)[:, None]).ravel(), minlength=256 * nb).reshape(nb, 256)
    p = counts / float(block * block)
    ent = -(p * np.log2(np.where(p > 0, p, 1.0))).sum(1)
    ent = ent.reshape(*lead, nh, nw).mean(-2)
    return ent[..., np.minimum(np.arange(w) // block, nw - 1)].astype(np.float32)


if __name__ == "__main__":
    flat = np.full((2, 32, 48), 7, np.uint8)
    assert np.all(column_entropy(flat) == 0)
    uniform = np.tile(np.arange(256, dtype=np.uint8).reshape(16, 16), (2, 3))      # every block holds 0..255 once
    assert np.allclose(column_entropy(uniform), 8.0)
    half = np.zeros((16, 40), np.uint8)
    half[:8] = 200                                                                  # two values, half each: 1 bit
    e = column_entropy(half)
    assert e.shape == (40,) and np.allclose(e, 1.0)                                 # columns 32..39 reuse block 1
    mixed = np.concatenate([flat[0, :16, :16], uniform[:16, :16]], 1)
    assert np.allclose(column_entropy(mixed), [0.0] * 16 + [8.0] * 16)
    print("self-check ok")
