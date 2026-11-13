"""Sample figure for test 6: one fold-fifth frame as a top-down fan, GT / R-GRT clean / R-GRT rain S3 / R-GRT rain S3 + normaliser.
CPU only. Frame = the one with the median extra occupied cells (rain S3 minus clean) among the 2,727 rows the Explore normaliser scored (not cherry-picked).
Stored caches read: data_s4/cache/radar_bev/{clean,rain_s3}/outdoor/fifth/occ.npy (logit > 0), cache/lidar_bev/clean (GT),
explore/grt-multiframe/rain_mech/grt/rain_s3_normbin (normaliser, op -3.5 -> prob uint8 >= 8, illustration only; scoring uses the float path).
  CUDA_VISIBLE_DEVICES= IQ1M_DATA=/home/nas/Personal/Andy/data_s4 envs/grt/bin/python presentation/v4-catchup/make_rain_sample.py --font-dir <fira dir>
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "eval"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import figures as F

ap = argparse.ArgumentParser(); ap.add_argument("--font-dir"); a = ap.parse_args()
if a.font_dir:
    for f in Path(a.font_dir).glob("*.ttf"): fm.fontManager.addfont(str(f))
    plt.rcParams["font.family"] = ["Fira Sans", "DejaVu Sans"]
D = Path("/home/nas/Personal/Andy/data_s4")
E = D / "explore/grt-multiframe/rain_mech/grt"
rows = np.load(E / "rain_s3_normbin/outdoor/fifth/rows.npy")
prob = np.load(E / "rain_s3_normbin/outdoor/fifth/prob.npy", mmap_mode="r")
cprob = np.load(E / "clean_normbin/outdoor/fifth/prob.npy", mmap_mode="r")
occ_c = np.load(D / "cache/radar_bev/clean/outdoor/fifth/occ.npy", mmap_mode="r")
occ_r = np.load(D / "cache/radar_bev/rain_s3/outdoor/fifth/occ.npy", mmap_mode="r")
gt = np.load(D / "cache/lidar_bev/clean/outdoor/fifth/occ.npy", mmap_mode="r")
TH = 8  # sigmoid(-3.5) * 255 = 7.5
def up(arr, i): return np.unpackbits(arr[i], axis=-1, count=256).astype(bool)
sub = rows[::10]  # every 10th scored row keeps the pass cheap
extra = np.array([up(occ_r, r).sum() - up(occ_c, r).sum() for r in sub])
k = int(np.argsort(extra)[len(extra) // 2]); r = int(sub[k]); kk = int(np.where(rows == r)[0][0])
stats = {"frame_row": r, "extra_cells_median": int(extra[k]),
         "mean_cells": {"gt": float(np.mean([up(gt, x).sum() for x in sub])), "clean": float(np.mean([up(occ_c, x).sum() for x in sub])),
                        "rain_s3": float(np.mean([up(occ_r, x).sum() for x in sub])),
                        "clean_norm_ge8": float(np.mean([(cprob[int(np.where(rows == x)[0][0])] >= TH).sum() for x in sub])),
                        "rain_s3_norm_ge8": float(np.mean([(prob[int(np.where(rows == x)[0][0])] >= TH).sum() for x in sub]))},
         "n_frames_for_means": int(len(sub))}
J, IR, VALID = F.fan_lookup()
def heat(pr): return np.where(VALID, pr[J, IR] / 255.0, np.nan)
panels = [("LiDAR GT (clean)", up(gt, r), True), ("R-GRT clean, stored map\np > 0.5", up(occ_c, r), True), ("R-GRT rain S3, stored map\np > 0.5", up(occ_r, r), True),
          ("R-GRT clean + normaliser\nprobability (heat)", cprob[kk], False), ("R-GRT rain S3 + normaliser\nprobability (heat)", prob[kk], False)]
fig, axs = plt.subplots(1, 5, figsize=(12.6, 3.45), dpi=170)
for ax, (t, m, isbool) in zip(axs, panels):
    if isbool:
        ax.imshow(F.to_fan(m, thicken=2), cmap="gray_r", vmin=0, vmax=1, extent=(-F.RMAX, F.RMAX, 0, F.RMAX))
        sub_t = f"{int(m.sum()):,} cells"
    else:
        ax.imshow(heat(m), cmap="viridis", vmin=0, vmax=1, extent=(-F.RMAX, F.RMAX, 0, F.RMAX)); sub_t = "dark = 0, yellow = 1"
    ax.set_title(f"{t}\n{sub_t}", fontsize=10.5, color="#23373B"); ax.set_xlim(-12, 12); ax.set_ylim(0, 16)
    ax.set_xticks([-10, 0, 10]); ax.set_yticks([0, 5, 10, 15]); ax.tick_params(labelsize=8.5)
    for sp in ax.spines.values(): sp.set_color("#8A9099")
axs[0].set_ylabel("range ahead (m)", fontsize=10)
fig.subplots_adjust(left=0.04, right=0.995, top=0.80, bottom=0.10, wspace=0.12)
out = Path(__file__).parent / "figs"; fig.savefig(out / "rainsample.png"); (out / "rainsample.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
