"""The B1 stores (design section 9): an IQ1M_DATA tree and a v4 store whose GRT maps are B1's, built from symlinks to the formal data so nothing formal is written or changed.

  <OUT>/b1/data   IQ1M_DATA for the B1 forwards: everything of the stride-4 root linked, except cache/radar_bev/clean/<dev trace>/prob.npy (B1 maps on the gated rows, zeros elsewhere)
  <OUT>/b1/v4     V4_ROOT / SCOREBOARD_ROOT: cache/{frames,cfar_meta,ra,rows}, runs and opoints.json linked or copied; cache/radar_bev/<variant>/<trace>/prob.npy are B1 maps;
                  logits/ and records/ are written here (never into the formal store)
Only the gated rows of a B1 map are ever read (the forward lists exactly those rows), so the arrays are sparse files: the rows that are not gated stay zero.
"""
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.gate.paths import OUT, V4, refuse_final  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

B1 = OUT / "b1"
B1_DATA = B1 / "data"
B1_V4 = B1 / "v4"
DEV_TRACES = os.environ["B1_TRACES"].split(",") if os.environ.get("B1_TRACES") else ["outdoor/fifth", "outdoor/shadyside.central", "bike/ptbreeze.back", "bike/ptbreeze.out"]   # B1_TRACES: the real-world captures


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() and not dst.is_symlink():
        dst.symlink_to(src)


def prob_path(variant: str, trace: str) -> Path:
    return (B1_DATA / "cache/radar_bev/clean" if variant == "clean" else B1_V4 / "cache/radar_bev" / variant) / refuse_final(trace) / "prob.npy"


def build() -> None:
    for e in DATA.iterdir():
        if e.name not in ("cache", "explore"):
            link(e, B1_DATA / e.name)
    for e in (DATA / "cache").iterdir():
        if e.name != "radar_bev":
            link(e, B1_DATA / "cache" / e.name)
    for e in (DATA / "cache/radar_bev").iterdir():
        if e.name != "clean":
            link(e, B1_DATA / "cache/radar_bev" / e.name)
    for t in DEV_TRACES:
        for f in (DATA / "cache/radar_bev/clean" / t).iterdir():
            if f.name != "prob.npy":
                link(f, B1_DATA / "cache/radar_bev/clean" / t / f.name)
    for name in ("frames", "cfar_meta", "ra", "rows"):
        if (V4 / "cache" / name).exists():
            link(V4 / "cache" / name, B1_V4 / "cache" / name)
    if (V4 / "runs").exists():
        link(V4 / "runs", B1_V4 / "runs")
    if (V4 / "opoints.json").exists() and not (B1_V4 / "opoints.json").exists():
        shutil.copy(V4 / "opoints.json", B1_V4 / "opoints.json")
    print("b1 stores:", B1_DATA, B1_V4)


def build_ctl() -> None:
    """The control store: the formal v3.2 maps (cache/radar_bev linked) so the same gated rows can be re-forwarded unnormalised. Use with IQ1M_DATA = the formal stride-4 root."""
    ctl = B1 / "ctl"
    for name in ("frames", "cfar_meta", "ra", "rows", "radar_bev"):
        link(V4 / "cache" / name, ctl / "cache" / name)
    link(V4 / "runs", ctl / "runs")
    if not (ctl / "opoints.json").exists():
        shutil.copy(V4 / "opoints.json", ctl / "opoints.json")
    print("control store:", ctl)


def sparse_prob(variant: str, trace: str) -> np.ndarray:
    """The (sparse) uint8 [N, 1024, 256] B1 map array of a variant and trace, created on first use; `ts.npy` is linked from the formal cache."""
    p = prob_path(variant, trace)
    src = (DATA / "cache/radar_bev/clean" if variant == "clean" else V4 / "cache/radar_bev" / variant) / trace
    link(src / "ts.npy", p.parent / "ts.npy")
    n = len(np.load(src / "ts.npy"))
    if p.exists():
        return np.load(p, mmap_mode="r+")
    p.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(p, "w+", np.uint8, (n, 1024, 256))


if __name__ == "__main__":
    build()
    if not os.environ.get("B1_TRACES"):
        build_ctl()
