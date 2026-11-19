"""explore/motion-velocity, EXPLORATORY context control: for every box of extract.py's boxes.json, the GRT decoder token 3 azimuth patches (about 8.4 deg) to
the side at the same range patch (towards the image centre), i.e. the scene next to the object but not the object. Writes tokens_off.npy (fp16 [n, 512]) and the
offset used per box (offset_patch.npy); also tokens_off_r.npy (same azimuth, 2 range patches = 2.8 m away) and tokens_off_a10.npy (10 azimuth patches = 28 deg
away). The 3-patch azimuth offset is inside the ~14 deg azimuth beam of the 8 virtual antennas, so it can still hold the object's own sidelobe energy; the range offset cannot. If a probe on these predicts the object's motion, the token probe can lean on scene context, not on the object's Doppler.

  IQ1M_DATA=<root>/data_s4 nice -n 19 python explore/motion_velocity/offset_tokens.py --data $IQ1M_DATA/explore/motion-velocity
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from fusion.dev_split import refuse_final  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

TOK = Path(DATA) / "cache/grt_tokens/occ2d_small/clean"
RES, N_AZ, N_RNG, OFF = 0.0874, 1024, 256, 3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    D = Path(a.data)
    recs = json.load(open(D / "boxes.json"))
    mm, out, out_r, out_a10, offs = {}, [], [], [], []
    for r in recs:
        t = refuse_final([r["trace"]])[0]
        if t not in mm:
            mm[t] = np.load(TOK / t / "tokens.npy", mmap_mode="r")
        ia = int(round((r["az"] + 90) / 180 * (N_AZ - 1)))
        pa, pr = ia // 16, min(int(r["range"] / RES), N_RNG - 1) // 16
        o = OFF if pa < 32 else -OFF                         # towards the centre of the 64 azimuth patches
        out.append(np.asarray(mm[t][r["row"], (pa + o) * 16 + pr], np.float16))
        orr = 2 if pr < 14 else -2                           # same azimuth, 2 range patches (2.8 m) away: no spill (range resolution 8.7 cm)
        out_r.append(np.asarray(mm[t][r["row"], pa * 16 + pr + orr], np.float16))
        oa = 10 if pa < 32 else -10                          # 10 azimuth patches (28 deg): outside the ~14 deg beam of 8 virtual antennas
        out_a10.append(np.asarray(mm[t][r["row"], (pa + oa) * 16 + pr], np.float16))
        offs.append(o)
    np.save(D / "tokens_off.npy", np.stack(out))
    np.save(D / "tokens_off_r.npy", np.stack(out_r))
    np.save(D / "tokens_off_a10.npy", np.stack(out_a10))
    np.save(D / "offset_patch.npy", np.array(offs, np.int8))
    print("done", len(out))


if __name__ == "__main__":
    main()
