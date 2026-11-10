"""Qualitative look at the existing radar box heads on Po-Lin's red-rover captures (Po-Lin 11/11, via main): a contact sheet, not a score. No AP.

Frame rule, fixed in this file before any head output was computed (`rows` writes it with the row list, `vru` adds the teacher picks, `render` is
the only stage that runs a head):
  1. Candidates: the capture's test rows (every 4th GT row, sbev.data.test_rows) inside `primary` windows (realworld/segments.py labels, frozen in
     docs/designs/v4-realworld.md section 11), pooled per condition in (capture, row) order.
  2. Evenly spaced: N rows per condition (day 8, dusk 4, night 12), candidate index floor((k + 0.5) * n / N), k = 0..N-1.
  3. Teacher picks, up to 6 more, chosen from the LiDAR teacher's boxes only (never from a head): the candidates ranked by the number of teacher
     VRU boxes (pedestrian / bicycle above the det_teacher.yaml thresholds) within 10 m in the FOV, ties by the nearest VRU, then (capture, row);
     a pick is skipped if it is within 10 s of a row already chosen; rows with no VRU in 10 m are never picked.
Teacher: VoxelNeXt (nuScenes, OpenPCDet; the det-v1 target, detect/run_lidar_detector.py, GPUs 0-1 only, CLAUDE.md rule 14) on the LiDAR of every
candidate row, filtered as configs/det_teacher.yaml. Provisional pseudo-labels, no review. Heads, unchanged, both trained on fold fifth's split:
  legacy R head  data_s4/results/fusion/head_r_fifth_s0 (detect/head_v3.py, protocol v3 item 11; OpenBox teacher), its stored per-class
                 score threshold and NMS radius (results/det3d/head_r_fifth_s0.json "selection.head")
  B2 R head      data_s4/results/det_v1/b2/b2_head_r_fifth_s0 (VoxelNeXt targets, provisional); its selection stores only the NMS radius (chosen
                 by validation AP, no score threshold), so its boxes are drawn at the legacy head's per-class thresholds, labelled as such.
Input of both heads: GRT's clean pre-threshold probability map (cache/radar_bev/clean/<trace>/prob.npy, max-pooled x4 over azimuth), the same
occ2d checkpoint the heads were trained on (sha256 840a48ee...).

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 IQ1M_STRIDE=4 python realworld/det_qual.py rows --segments <labels dir>
  ... envs/pcdet: realworld/det_qual.py teacher --gpu 0        (GPU 0 or 1; booked on the realworld ledger line)
  ... python realworld/det_qual.py vru
  ... python realworld/det_qual.py render --device cuda:0
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OUT = REPO / "docs/figures/v4-realworld/det-qual"
N_PER = {"day": 8, "dusk": 4, "night": 12}
N_TEACHER, VRU_NEAR_M, MIN_GAP_S = 6, 10.0, 10.0
TEACHER = "voxelnext_rw_detqual"
HEADS = {"legacy R head (OpenBox targets)": "results/fusion/head_r_fifth_s0", "B2 R head (VoxelNeXt targets, provisional)": "results/det_v1/b2/b2_head_r_fifth_s0"}
LEGACY_SEL = "results/det3d/head_r_fifth_s0.json"


def even(n: int, k: int) -> list:
    """k evenly spaced indices into n candidates (bin centres)."""
    k = min(k, n)
    return [int(np.floor((i + 0.5) * n / k)) for i in range(k)]


def candidates(seg_dir: Path) -> dict:
    """condition -> [(trace, gt row, ts)] in (capture, row) order: test rows in primary windows."""
    from iq1m_paths import DATA
    from realworld.v4_score import primary_mask
    from sbev.data import test_rows
    caps = yaml.safe_load(open(REPO / "configs/realworld_v4.yaml"))["captures"]
    out = {}
    for cap, cond in caps.items():
        t = f"realworld/{cap}"
        rows = test_rows(t)
        ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
        keep = primary_mask(ts, json.load(open(seg_dir / f"{cap}.json")))
        out.setdefault(cond, []).extend((t, int(r), float(s)) for r, s in zip(rows[keep], ts[keep]))
    return out


def teacher_boxes(det: dict, frame: int, cfg: dict) -> list:
    """[(group, cls, score, x, y, z, dx, dy, dz, yaw)] of one LiDAR frame: det_teacher.yaml classes and thresholds, FOV and range."""
    from detect.run_lidar_detector import CLASSES
    from eval.figures import FOV, RMAX
    group = {c: g for g, cs in cfg["groups"].items() for c in cs}
    out = []
    for k in np.flatnonzero(det["frame"] == frame):
        c = CLASSES[int(det["labels"][k]) - 1]
        if c not in cfg["classes"] or c not in group or det["scores"][k] < cfg["classes"][c]["thresh"]:
            continue
        x, y = det["boxes"][k, :2]
        az = -np.degrees(np.arctan2(y, x))
        if FOV[0] < az < FOV[1] and np.hypot(x, y) < RMAX:
            out.append((group[c], c, float(det["scores"][k]), *map(float, det["boxes"][k, :7])))
    return out


def lidar_frame_of(trace: str, rows: list) -> dict:
    """GT row -> LiDAR frame index (within 1 ms), as detect/run_lidar_detector.py --rows-file."""
    from detect.iq1m_lidar import LidarFrames
    from iq1m_paths import DATA
    lf_ts = np.asarray(LidarFrames(trace, with_rfl=False).ts)
    gt = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")[np.asarray(rows, int)]
    near = np.searchsorted(lf_ts, gt).clip(1, len(lf_ts) - 1)
    near = np.where(np.abs(lf_ts[near] - gt) < np.abs(lf_ts[near - 1] - gt), near, near - 1)
    return {int(r): int(n) for r, n, g in zip(rows, near, gt) if abs(lf_ts[n] - g) < 1e-3}


# ----- stages -----

def cmd_rows(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cand = candidates(a.segments)
    sel = {c: [cand[c][i][:2] for i in even(len(cand[c]), N_PER[c])] for c in N_PER}
    json.dump({"rule": __doc__.split("Frame rule")[1].split("Teacher:")[0].strip(), "candidates": {c: len(v) for c, v in cand.items()},
               "even": sel, "teacher_picks": None}, open(OUT / "rows.json", "w"), indent=1)
    rf = {}
    for c in cand.values():
        for t, r, _ in c:
            rf.setdefault(t, []).append(r)
    json.dump(rf, open(OUT / "teacher_rows.json", "w"))
    print({c: (len(cand[c]), len(sel[c])) for c in cand})


def cmd_teacher(a) -> None:
    """pcdet env: VoxelNeXt on every candidate row, on a compute-8.6 GPU; any "Error!" line fails the run (rule 14)."""
    from iq1m_paths import DATA
    from realworld.ledger import gpu_step
    cc = subprocess.run(["nvidia-smi", "-i", str(a.gpu), "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if cc != "8.6":
        raise SystemExit(f"GPU {a.gpu} has compute capability {cc}: OpenPCDet runs on GPUs 0-1 only (CLAUDE.md rule 14)")
    rf = json.load(open(OUT / "teacher_rows.json"))
    with gpu_step("detqual voxelnext teacher", 0.2):
        for t in rf:
            if (DATA / "cache/det" / TEACHER / t / "det.npz").exists():
                continue
            log = DATA / "logs" / f"detqual_vxn_{t.replace('/', '_')}.log"
            with open(log, "w") as f:
                r = subprocess.run([sys.executable, "detect/run_lidar_detector.py", "--trace", t, "--rows-file", str(OUT / "teacher_rows.json"),
                                    "--gpu", str(a.gpu), "--name", TEACHER, "--out", str(DATA / "cache/det"), "--empty-on-sparse"], cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
            text = log.read_text()
            if r.returncode or "Error!" in text:
                raise SystemExit(f"{t}: VoxelNeXt failed ({text.count('Error!')} NMS errors), see {log}")
            print(f"{t}: {text.strip().splitlines()[-1]}", flush=True)


def load_teacher(t: str) -> dict:
    from iq1m_paths import DATA
    return dict(np.load(DATA / "cache/det" / TEACHER / t / "det.npz"))


def vru_rank(cands: list, boxes_of: dict) -> list:
    """cands [(trace, row, ts)], boxes_of {(trace, row): teacher boxes} -> the teacher picks (rule 3), without the time gap."""
    scored = []
    for t, r, s in cands:
        d = [np.hypot(b[3], b[4]) for b in boxes_of.get((t, r), []) if b[0] == "vru"]
        d = [x for x in d if x < VRU_NEAR_M]
        if d:
            scored.append((-len(d), min(d), t, r, s))
    return sorted(scored)


def pick_teacher(ranked: list, chosen: list, n: int = N_TEACHER) -> list:
    """ranked from vru_rank; chosen [(trace, ts)]: greedy, skipping rows within MIN_GAP_S of a chosen row of the same capture."""
    out, taken = [], list(chosen)
    for _, _, t, r, s in ranked:
        if len(out) == n:
            break
        if all(t != t2 or abs(s - s2) >= MIN_GAP_S for t2, s2 in taken):
            out.append((t, r))
            taken.append((t, s))
    return out


def cmd_vru(a) -> None:
    sel = json.load(open(OUT / "rows.json"))
    if sel["teacher_picks"] is not None:
        raise SystemExit("teacher picks already made; the rule is applied once")
    cfg = yaml.safe_load(open(REPO / "configs/det_teacher.yaml"))
    cand = candidates(a.segments)
    allc = [x for c in ("day", "dusk", "night") for x in cand[c]]
    boxes_of, frames = {}, {}
    for t in {x[0] for x in allc}:
        det = load_teacher(t)
        rows = [r for t2, r, _ in allc if t2 == t]
        for r, fr in lidar_frame_of(t, rows).items():
            boxes_of[(t, r)] = teacher_boxes(det, fr, cfg)
    ts_of = {(t, r): s for t, r, s in allc}
    chosen = [(t, ts_of[(t, r)]) for c in sel["even"].values() for t, r in c]
    picks = pick_teacher(vru_rank(allc, boxes_of), chosen)
    cond_of = {(t, r): c for c, v in cand.items() for t, r, _ in v}
    sel["teacher_picks"] = [[t, r, cond_of[(t, r)], sum(1 for b in boxes_of[(t, r)] if b[0] == "vru" and np.hypot(b[3], b[4]) < VRU_NEAR_M)] for t, r in picks]
    sel["teacher_vru_rows"] = sum(1 for v in boxes_of.values() if any(b[0] == "vru" and np.hypot(b[3], b[4]) < VRU_NEAR_M for b in v))
    json.dump(sel, open(OUT / "rows.json", "w"), indent=1)
    print(sel["teacher_picks"])


def head_dets(dev: str, frames: list) -> dict:
    """{head name: [boxes per frame after NMS and the drawn score threshold]} for frames [(trace, row)]."""
    import torch
    from detect.head_v3 import NA, NR, POOL, Head, head_boxes, nms
    from iq1m_paths import DATA, SWEEP_DATA
    legacy = json.load(open(SWEEP_DATA / LEGACY_SEL))["selection"]["head"]
    maps = []
    for t, r in frames:
        prob = np.load(DATA / "cache/radar_bev/clean" / t / "prob.npy", mmap_mode="r")
        n_gt = len(np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy"))
        assert prob.shape[0] == n_gt, f"{t}: radar maps not row-aligned with GT"
        maps.append(np.asarray(prob[r]).reshape(NA, POOL, NR).max(1))
    x = torch.from_numpy(np.stack(maps))
    out = {}
    for name, rel in HEADS.items():
        h = Head(1).to(dev)
        h.load_state_dict(torch.load(SWEEP_DATA / rel / "head.pt", map_location=dev, weights_only=True))
        h.eval()
        sel = json.load(open(SWEEP_DATA / rel / "selection.json"))
        sel = sel.get("head", sel.get("selection"))
        radius = {g: sel[g]["nms"] for g in ("vru", "vehicle")}
        thr = {g: legacy[g]["thr"] for g in ("vru", "vehicle")}
        out[name] = [[p for p in nms(ps, radius) if p[1] >= thr[p[0]]] for ps in head_boxes(h, x)]
    return out


def corners(b) -> np.ndarray:
    """teacher box (x, y, z, dx, dy, dz, yaw) -> [8, 3] corners."""
    x, y, z, dx, dy, dz, yaw = b
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            for sz in (-0.5, 0.5):
                pts.append([x + c * sx * dx - s * sy * dy, y + s * sx * dx + c * sy * dy, z + sz * dz])
    return np.array(pts)


def rect(ax, x, y, l, w, yaw, **kw):
    """Box in BEV, plotted with (right, forward) = (-y, x)."""
    c, s = np.cos(yaw), np.sin(yaw)
    p = np.array([[sx * l / 2, sy * w / 2] for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1))])
    gx, gy = x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]
    ax.plot(-gy, gx, **kw)


def panel(fig, spec, frame: tuple, cond: str, tag: str, tboxes: list, heads: dict, cfar: np.ndarray, prob: np.ndarray, img: np.ndarray, cam) -> None:
    from matplotlib.patches import Rectangle
    from eval.figures import FOV, N_AZ, RES, RMAX
    from eval.style import FP, ink
    t, r = frame
    g = spec.subgridspec(1, 2, width_ratios=[1.45, 1], wspace=0.03)
    a = fig.add_subplot(g[0])
    a.imshow(img)
    for b in tboxes:
        uv, ok = cam.pixels(corners(b[3:10]))
        if ok.all():
            u0, v0 = uv.min(0)
            u1, v1 = uv.max(0)
            a.add_patch(Rectangle((u0, v0), u1 - u0, v1 - v0, fill=False, lw=1.6, ec="#FFFFFF" if b[0] == "vehicle" else "#FFD43B"))
    a.set_axis_off()
    a.set_title(f"{cond} {tag} | {t.split('/')[-1]} row {r}", fontsize=10, loc="left")
    b_ax = fig.add_subplot(g[1])
    az = np.radians(np.linspace(-90, 90, N_AZ))
    rr = (np.arange(prob.shape[1]) + 0.5) * RES
    A, R = np.meshgrid(az, rr, indexing="ij")
    X, Y = R * np.cos(-A), R * np.sin(-A)
    p = prob.astype(float) / 255
    b_ax.pcolormesh(-Y, X, np.ma.masked_less(p, 3 / 255), cmap="Greys", vmin=0, vmax=0.5, shading="auto", rasterized=True)   # dark = high, >= 0.5 black
    if len(cfar):
        b_ax.scatter(-cfar[:, 1], cfar[:, 0], s=0.6, c="#2F6FB0", alpha=0.35, lw=0, label="CFAR 5 sweeps")
    for bx in tboxes:
        rect(b_ax, bx[3], bx[4], bx[6], bx[7], bx[9], color=ink("light"), lw=1.3)
    styles = {0: dict(color="#F0505A", lw=1.4), 1: dict(color=FP["light"], lw=1.2, ls="--")}
    for k, (name, boxes) in enumerate(heads.items()):
        for p_ in boxes:
            rect(b_ax, p_[2], p_[3], p_[4], p_[5], p_[6], **styles[k])
    for ang in FOV:
        e = np.radians(ang)
        b_ax.plot([0, RMAX * np.sin(e)], [0, RMAX * np.cos(e)], color="#BBBBBB", lw=0.6)     # BEV azimuth: negative = left
    b_ax.set_xlim(-RMAX * 0.85, RMAX * 0.85)
    b_ax.set_ylim(0, RMAX)
    b_ax.set_aspect("equal")
    b_ax.tick_params(labelsize=7)
    b_ax.set_title(f"teacher {sum(1 for x in tboxes if x[0] == 'vru')} VRU / {sum(1 for x in tboxes if x[0] == 'vehicle')} veh | "
                   + " | ".join(f"{'legacy' if k == 0 else 'B2'} {len(v)}" for k, v in enumerate(heads.values())), fontsize=8)


def cmd_render(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from detect.camera_labels import LabelCamera
    from iq1m_paths import DATA
    from realworld.ledger import gpu_step
    from realworld.v4_figure import camera_image
    from sbev.radar_meta import MetaSource
    from eval.style import FP, apply, ink
    apply("light")
    sel = json.load(open(OUT / "rows.json"))
    if sel["teacher_picks"] is None:
        raise SystemExit("run `vru` first: the frame list is fixed before any head runs")
    groups = [(c, "even", [tuple(x) for x in sel["even"][c]]) for c in ("day", "dusk", "night")]
    groups.append(("teacher picks", "VRU", [(t, r) for t, r, *_ in sel["teacher_picks"]]))
    cond_of = {tuple(x[:2]): x[2] for x in sel["teacher_picks"]}
    frames = [f for _, _, fs in groups for f in fs]
    with gpu_step("detqual heads", 0.02):
        dets = head_dets(a.device, frames)
    per = {f: {k: v[i] for k, v in dets.items()} for i, f in enumerate(frames)}
    cfg = yaml.safe_load(open(REPO / "configs/det_teacher.yaml"))
    meta = MetaSource(DATA / "scoreboard_v4/cache/cfar_meta", DATA, sweeps=5)
    cam = LabelCamera()
    teach = {t: load_teacher(t) for t in {f[0] for f in frames}}
    lfr = {t: lidar_frame_of(t, [r for t2, r in frames if t2 == t]) for t in teach}
    summary = []
    for name, tag, fs in groups:
        ncol = 2
        nrow = int(np.ceil(len(fs) / ncol))
        fig = plt.figure(figsize=(19.2, 4.3 * nrow + 0.9), dpi=100)
        g = fig.add_gridspec(nrow, ncol, hspace=0.18, wspace=0.06, left=0.01, right=0.99, top=1 - 0.35 / (4.3 * nrow + 0.9), bottom=0.7 / (4.3 * nrow + 0.9))
        for k, f in enumerate(fs):
            t, r = f
            tb = teacher_boxes(teach[t], lfr[t][r], cfg) if r in lfr[t] else []
            cf = meta.points("clean", t, r)
            prob = np.load(DATA / "cache/radar_bev/clean" / t / "prob.npy", mmap_mode="r")[r]
            cond = cond_of.get(f, name)
            panel(fig, g[k // ncol, k % ncol], f, cond, tag, tb, per[f], cf, np.asarray(prob), camera_image(t, r), cam)
            summary.append({"group": name, "condition": cond, "trace": t, "row": r, "teacher_vru": sum(1 for b in tb if b[0] == "vru"),
                            "teacher_vehicle": sum(1 for b in tb if b[0] == "vehicle"),
                            **{h: {"vru": sum(1 for p in v if p[0] == "vru"), "vehicle": sum(1 for p in v if p[0] == "vehicle")} for h, v in per[f].items()}})
        leg = [Line2D([], [], color=ink("light"), lw=1.3, label="VoxelNeXt teacher (provisional; on the camera: white vehicle, yellow VRU)"),
               Line2D([], [], color="#F0505A", lw=1.4, label="legacy R head (OpenBox targets), stored thresholds"),
               Line2D([], [], color=FP["light"], lw=1.2, ls="--", label="B2 R head (VoxelNeXt targets), legacy thresholds"),
               Line2D([], [], marker="o", ls="", color="#2F6FB0", ms=3, label="CFAR, 5 sweeps"),
               Line2D([], [], marker="s", ls="", color="#888888", ms=5, label="GRT probability (>= 3/255; black = 0.5 or more)")]
        fig.legend(handles=leg, ncol=3, loc="lower center", frameon=False, fontsize=10)
        p = OUT / f"sheet_{name.replace(' ', '_')}.png"
        fig.savefig(p, dpi=100)
        plt.close(fig)
        print(p, flush=True)
    json.dump(summary, open(OUT / "counts.json", "w"), indent=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["rows", "teacher", "vru", "render"])
    ap.add_argument("--segments", type=Path, help="realworld/segments.py output (frozen labels)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    {"rows": cmd_rows, "teacher": cmd_teacher, "vru": cmd_vru, "render": cmd_render}[a.stage](a)


if __name__ == "__main__":
    main()
