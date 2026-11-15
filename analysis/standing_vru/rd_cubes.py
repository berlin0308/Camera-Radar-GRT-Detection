"""Stage 3a (explore/standing-vru): GRT's range-Doppler cube (power, elevation summed) at every near-VRU row of fifth, for the Doppler-vs-static-line numbers.
CPU only, one dev trace. Reuses explore/radar_reflection/extract.run (cube + the released vel head, which we do not use here); only the output folder differs:
$IQ1M_DATA/explore/standing-vru/cubes/outdoor_fifth__svru.npz (rows, ts, P [n, 64 Doppler, 8 azimuth, 256 range]).

  IQ1M_DATA=<data_s4> IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES= nice -n 19 python analysis/standing_vru/rd_cubes.py
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import svru_lib as L  # noqa: E402
from explore.radar_reflection import extract as EX  # noqa: E402
from fusion.dev_split import refuse_final  # noqa: E402

TRACE = "outdoor/fifth"


def main() -> None:
    refuse_final([TRACE])
    torch.set_num_threads(4)
    T = L.truths("fifth")
    rows = np.array(sorted(set(T[T.near_vru].row.astype(int)) | {5820, 10368}), int)
    EX.OUT = L.DATA / "explore/standing-vru/cubes"
    EX.run(TRACE, rows, 8, 2, "__svru")


if __name__ == "__main__":
    main()
