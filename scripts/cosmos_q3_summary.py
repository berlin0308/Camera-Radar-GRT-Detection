"""One table for the Cosmos Q3 variants of a clip: Chamfer on the clip rows, LiDAR-edge score, brightness.

  python scripts/cosmos_q3_summary.py --rows 9334:9426 --ref C_clean_fov56 --ctrl ctrl_hr1 \
      --variants cosmos_Bs40_clean_hr1:data/cosmos/out/church1_hr_clean_Bs40/church1_hr_clean_Bs40.mp4 ...
Columns: Chamfer mean / median (m) on the rows (from data_s4/results/chamfer/<name>/outdoor/fifth/metrics.npz,
so a full-length file works), the same as % of the control, ground-fit rate, edge score at the yaml
extrinsics / null / search optimum (data/results/calibration/q3_<name>/report.json), mean brightness and
mean Sobel magnitude of frames 20 / 50 / 80 of the video (a night output must be darker than the input;
softer frames give lower Sobel).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from iq1m_paths import ROOT as B  # noqa: E402

CH = B / "data_s4/results/chamfer"
CAL = B / "data/results/calibration"


def chamfer(name, a, b):
    p = CH / name / "outdoor/fifth/metrics.npz"
    if not p.exists():
        return None
    m = np.load(p)["chamfer_m"][a:b]
    return float(m.mean()), float(np.median(m)), float(np.percentile(m, 90))


def edge(name):
    p = CAL / name / "report.json"
    if not p.exists():
        return None
    r = json.load(open(p))
    e = r["edge_score"]
    return e.get("camera_lidar_yaml"), e.get("null_mismatched_pairs_at_yaml"), e.get("optimum")


def video_stats(path, frames=(20, 50, 80)):
    if not path or not Path(path).exists():
        return None
    cap = cv2.VideoCapture(str(path))
    br, sb = [], []
    for k in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        br.append(g.mean())
        sb.append(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())
    return float(np.mean(br)), float(np.mean(sb))


def ground_fit(name):
    p = B / "data_s4/cache/camera_bev_cosmos" / name / "outdoor/fifth/meta.json"
    return json.load(open(p)).get("ground_fit_rate") if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", required=True, help="A:B")
    ap.add_argument("--ref", default="C_clean_fov56", help="real clean camera result")
    ap.add_argument("--ref-edge", help="edge report of the real frames (default q3_real_rows_A_B)")
    ap.add_argument("--ctrl", required=True, help="input-control variant name, e.g. ctrl_hr1")
    ap.add_argument("--ctrl-video", help="input clip mp4 (for brightness)")
    ap.add_argument("--variants", nargs="*", default=[], help="NAME[:VIDEO] ...")
    ap.add_argument("--out", help="write the markdown table here too")
    args = ap.parse_args()
    a, b = map(int, args.rows.split(":"))
    ref_edge = args.ref_edge or f"q3_real_rows_{a}_{b}"
    rows = [("real clean C", chamfer(args.ref, a, b), edge(ref_edge), None, None),
            ("input control", chamfer(f"C_{args.ctrl}_fov56", a, b), edge(f"q3_{args.ctrl}"),
             ground_fit(args.ctrl), video_stats(args.ctrl_video))]
    for v in args.variants:
        name, _, video = v.partition(":")
        rows.append((name, chamfer(f"C_{name}_fov56", a, b), edge(f"q3_{name}"), ground_fit(name), video_stats(video)))
    ctrl_mean = rows[1][1][0] if rows[1][1] else None
    ref_e = rows[0][2][0] if rows[0][2] else None
    # trained camera model (camnet tc_v1) on the same frames: C_tc_<name>_fov56; real = C_tc_clean_fov56
    tc = [chamfer("C_tc_clean_fov56", a, b), chamfer(f"C_tc_{args.ctrl}_fov56", a, b)] + \
         [chamfer(f"C_tc_{v.partition(':')[0]}_fov56", a, b) for v in args.variants]
    tc_ctrl = tc[1][0] if tc[1] else None
    lines = [f"rows {a}:{b} ({b - a} GT rows), ±56°; zero-shot = Depth Pro + ground scale, tc = trained camera (camnet tc_v1)",
             "| variant | zero-shot Chamfer mean / median / p90 (m) | vs control | ground fit | tc Chamfer mean / median (m) | vs tc control | edge @ yaml | null | optimum | edge vs real | brightness | sobel |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (name, c, e, g, vs), t in zip(rows, tc):
        cs = f"{c[0]:.3f} / {c[1]:.3f} / {c[2]:.2f}" if c else "—"
        rel = f"{(c[0] / ctrl_mean - 1) * 100:+.0f} %" if c and ctrl_mean else "—"
        tcs = f"{t[0]:.3f} / {t[1]:.3f}" if t else "—"
        tcr = f"{(t[0] / tc_ctrl - 1) * 100:+.0f} %" if t and tc_ctrl else "—"
        es = f"{e[0]:.3f} | {e[1]:.3f} | {e[2]:.3f}" if e and e[0] is not None else "— | — | —"
        er = f"{e[0] / ref_e:.2f}×" if e and e[0] is not None and ref_e else "—"
        gs = f"{g:.2f}" if g is not None else "—"
        vss = f"{vs[0]:.0f} | {vs[1]:.0f}" if vs else "— | —"
        lines.append(f"| {name} | {cs} | {rel} | {gs} | {tcs} | {tcr} | {es} | {er} | {vss} |")
    table = "\n".join(lines)
    print(table)
    if args.out:
        Path(args.out).write_text(table + "\n")


if __name__ == "__main__":
    main()
