"""Motion labels (moving / stopped / unknown) for det-v1 candidate boxes, Protocol v4 Amendment A section 3 (docs/designs/v4-amendment-strata.md).

A box's motion comes only from OpenBox teacher boxes of the same group on the neighbouring teacher rows (0.2 s apart, +-`window_rows`) and the ego pose in
`_radar/pose.npz` (planar x, y, yaw; radar frame = LiDAR frame ASSUMED, as for C+R-CFAR). Never radar Doppler, never a detection or a map of a method under test.
Every constant is read from configs/v4_strata.yaml; the file's sha256 is recorded in the output and must be the one registered in the amendment.

  1. Box -> world: p + R(yaw) [x, y] with the ego pose at the box's row.
  2. Chain: from the box, go forward and backward one teacher row at a time; take the nearest same-group OpenBox box (world frame) to the last matched centre inside the
     gate (VRU 0.8 m, vehicle 3.0 m); stop at the first row without one or without a valid pose. Samples = the box + the matches.
  3. Speed = norm of the least-squares slopes of world x(t), y(t) through the samples.
  4. moving: speed >= v_move and samples >= min_samples; stopped: speed <= v_stop and samples >= min_samples_stop; everything else unknown.
     A VoxelNeXt-source box is always unknown (it is by construction a box OpenBox lacks).

  python -m detect.motion_labels --folds fifth central ptbreeze      # CPU only; writes $IQ1M_DATA/results/v4_amend/motion_labels/<fold>.json and report.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

STRATA_YAML = REPO / "configs/v4_strata.yaml"
REGISTERED_SHA256 = "7757c24562db5dcb34b06b5d051fb835b31823be1d0128b7f5df5a15ef5700ff"    # docs/designs/v4-amendment-strata.md, header
TRACES = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}


def strata_config() -> tuple:
    """(config dict, sha256). Refuses a file that is not the registered one (amendment section 8)."""
    raw = STRATA_YAML.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != REGISTERED_SHA256:
        raise SystemExit(f"{STRATA_YAML.name}: sha256 {sha} is not the registered {REGISTERED_SHA256}")
    return yaml.safe_load(raw), sha


def to_world(x: float, y: float, pose: tuple) -> tuple:
    """Sensor-frame point -> world, pose = (px, py, yaw) of the sensor at that row."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return pose[0] + c * x - s * y, pose[1] + s * x + c * y


def chain(anchor: tuple, row: int, group: str, boxes_world: dict, ts: np.ndarray, valid: np.ndarray, cfg: dict) -> tuple:
    """-> (times [n], world xy [n, 2]) of the contiguous track through `anchor` (world x, y) at `row`, sorted by time.
    boxes_world: row -> {group: array [m, 2] of world centres}."""
    m, gate = cfg["motion"]["window_rows"], cfg["motion"]["gate_m"][group]
    pts = [(row, anchor)]
    for step in (1, -1):
        last = anchor
        for k in range(1, m + 1):
            r = row + step * k
            if r < 0 or r >= len(ts) or not valid[r]:
                break
            cand = boxes_world.get(r, {}).get(group)
            if cand is None or len(cand) == 0:
                break
            d = np.hypot(cand[:, 0] - last[0], cand[:, 1] - last[1])
            j = int(np.argmin(d))
            if d[j] > gate:
                break
            last = (float(cand[j, 0]), float(cand[j, 1]))
            pts.append((r, last))
    pts.sort(key=lambda p: p[0])
    t = np.array([ts[r] for r, _ in pts])
    xy = np.array([p for _, p in pts])
    return t, xy


def speed_of(t: np.ndarray, xy: np.ndarray) -> float:
    """Norm of the least-squares slopes of x(t), y(t); nan with fewer than 2 samples."""
    if len(t) < 2:
        return float("nan")
    tc = t - t.mean()
    den = float((tc ** 2).sum())
    return float(np.hypot((tc * (xy[:, 0] - xy[:, 0].mean())).sum() / den, (tc * (xy[:, 1] - xy[:, 1].mean())).sum() / den))


def label_of(speed: float, n: int, cfg: dict) -> str:
    mo = cfg["motion"]
    if n >= mo["min_samples"] and speed >= mo["v_move_mps"]:
        return "moving"
    if n >= mo["min_samples_stop"] and speed <= mo["v_stop_mps"]:
        return "stopped"
    return "unknown"


def counted(b: dict, cfg_det: dict) -> bool:
    """det-v1 ignore regions that are known from the candidate record: a VRU inside a vehicle, an occluded pedestrian (visible extent under occluded_extent_m)."""
    if b["group"] == "vru" and (b.get("in_vehicle") or (b["source"] == "openbox" and b["e"] < cfg_det["occluded_extent_m"])):
        return False
    return True


def fold_labels(fold: str, cfg: dict, cfg_det: dict, data: Path) -> list:
    from bev.cfar_sweeps import Pose
    from detect import gt_candidates as GC
    out = []
    for trace in TRACES[fold]:
        cand = json.load(open(data / "labels/det_gt/work" / f"candidates__{trace.replace('/', '_')}.json"))["boxes"]
        lts = np.load(data / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
        pose = Pose(data / "iq1m" / trace / "_radar/pose.npz", lts)
        ob = GC.openbox(trace, set(range(len(lts))))                  # every teacher row, in-region OpenBox boxes
        world = {}
        for r, bs in ob.items():
            if not bs or not pose.valid[r]:
                continue
            pr = (pose.x[r], pose.y[r], pose.yaw[r])
            for g in ("vru", "vehicle"):
                w = [to_world(b["x"], b["y"], pr) for b in bs if b["group"] == g]
                if w:
                    world.setdefault(r, {})[g] = np.array(w)
        for b in cand:
            rec = {"trace": trace, "row": b["row"], "source": b["source"], "src_idx": b["src_idx"], "group": b["group"], "range": b["range"],
                   "counted": counted(b, cfg_det)}
            r = b["row"]
            if b["source"] != "openbox" or not pose.valid[r]:
                rec.update(motion="unknown", speed=None, n=1, why="voxelnext" if b["source"] != "openbox" else "no pose")
            else:
                a = to_world(b["x"], b["y"], (pose.x[r], pose.y[r], pose.yaw[r]))
                t, xy = chain(a, r, b["group"], world, lts, pose.valid, cfg)
                sp = speed_of(t, xy)
                rec.update(motion=label_of(sp, len(t), cfg), speed=None if np.isnan(sp) else round(sp, 4), n=int(len(t)), why="openbox")
            out.append(rec)
    return out


def summary(recs: list, cfg: dict) -> dict:
    """Per class x distance bucket: counts of counted boxes by motion label, speed quantiles of chained OpenBox boxes, unknown share and VoxelNeXt share."""
    near, far = cfg["distance"]["near"], cfg["distance"]["far"]
    out = {}
    for g in cfg["classes"]:
        for name, (lo, hi) in (("near", near), ("far", far)):
            rs = [r for r in recs if r["group"] == g and r["counted"] and lo <= r["range"] < hi]
            n = len(rs)
            by = {k: sum(r["motion"] == k for r in rs) for k in ("moving", "stopped", "unknown")}
            sp = np.array([r["speed"] for r in rs if r["speed"] is not None and r["n"] >= cfg["motion"]["min_samples"]])
            out[f"{g}_{name}"] = {
                "boxes": n, **by, "unknown_share": round(by["unknown"] / n, 4) if n else None,
                "voxelnext_share": round(sum(r["source"] != "openbox" for r in rs) / n, 4) if n else None,
                "n_speed": int(len(sp)),
                "speed_q": {q: round(float(np.percentile(sp, q)), 3) for q in (5, 25, 50, 75, 95)} if len(sp) else None,
                "n_samples_hist": {int(k): int(v) for k, v in zip(*np.unique([r["n"] for r in rs if r["source"] == "openbox"], return_counts=True))},
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folds", nargs="+", default=list(TRACES), choices=list(TRACES))
    a = ap.parse_args()
    from iq1m_paths import DATA
    cfg, sha = strata_config()
    cfg_det = yaml.safe_load(open(REPO / "configs/det_protocol.yaml"))
    outdir = Path(DATA) / "results/v4_amend/motion_labels"
    outdir.mkdir(parents=True, exist_ok=True)
    report = {"strata_config_sha256": sha}
    for f in a.folds:
        if f not in cfg["folds"]:
            raise SystemExit(f"{f}: not a development fold")
        recs = fold_labels(f, cfg, cfg_det, Path(DATA))
        (outdir / f"{f}.json").write_text(json.dumps({"strata_config_sha256": sha, "labels": recs}))
        report[f] = summary(recs, cfg)
        print(f, json.dumps(report[f]["vru_near"]), flush=True)
    (outdir / "report.json").write_text(json.dumps(report, indent=1))
    print("MOTION LABELS DONE", flush=True)


if __name__ == "__main__":
    main()
