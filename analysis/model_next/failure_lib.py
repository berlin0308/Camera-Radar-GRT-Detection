"""Failure-mode analysis helpers for explore/model-next (CPU only, dev folds only, read-only on every pipeline module).

* `traced_match`: a copy of eval/det_score.match_frame's rules that also records WHICH detection matched which truth and why every other detection
  was not a true positive. `check_against_match_frame` asserts it reproduces match_frame's (score, tp) entries exactly, so the traced numbers are the scorer's.
* `Context`: per-fold data the slices need: det-v1 truths with their label records, GRT probability-map response in a footprint, CFAR point counts,
  ego speed, world positions for temporal linking, motion labels (Amendment A).
Nothing here reads a final fold: folds come from detect.rtok.FOLD_TRACES (dev only).
"""
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402

CFG = S.CFG
GROUPS = S.GROUPS


# ------------------------------------------------------------------ traced matcher

def traced_match(dets: list, truths: list, cfg: dict = CFG, radius: dict | None = None, region: bool = True) -> dict:
    """Same rules as det_score.match_frame with bucket=None (all ranges), plus per-detection and per-truth records.

    dets: [(group, score, x, y, ...)] after NMS. Returns {"dets": [rec], "truth_hit": {truth idx: det idx}} where rec =
    {"i": index in dets, "g", "s", "x", "y", "out": outcome, "t": matched truth idx or None, "near": truth idx it duplicated / was absorbed by}.
    outcome in: tp | dup | absorbed_group | absorbed_ignore | oos (outside region and band) | fp | fp_band (inside the edge band, not counted)."""
    rad = S.radii(cfg, radius)
    recs, hit = [], {}
    for g in GROUPS:
        counted = [(i, t) for i, t in enumerate(truths) if t.group == g and t.kind == "counted"]
        ign = [(i, t) for i, t in enumerate(truths) if t.group == g and t.kind == "ignore"]
        used, spare = set(), {i: t.cap for i, t in counted}
        icap = {i: t.cap for i, t in ign}
        idx = [k for k, d in enumerate(dets) if d[0] == g]
        for k in sorted(idx, key=lambda k: (-dets[k][1], -dets[k][2], -dets[k][3])):
            d = dets[k]
            s, px, py = d[1], d[2], d[3]
            rec = {"i": k, "g": g, "s": s, "x": px, "y": py, "out": None, "t": None, "near": None}
            recs.append(rec)
            m = S.region_margin(px, py, cfg) if region else math.inf
            if m < -rad[g] and not any(S.distance(g, px, py, t, cfg) < rad[g] for _, t in counted):
                rec["out"] = "oos"
                continue
            best = None
            for i, t in counted:
                if i in used:
                    continue
                dd = S.distance(g, px, py, t, cfg)
                if dd < rad[g]:
                    key = (dd, math.hypot(px - t.x, py - t.y), i)
                    if best is None or key < best[0]:
                        best = (key, i)
            if best is not None:
                used.add(best[1])
                tt = truths[best[1]]
                if S.in_region(tt.x, tt.y, cfg):
                    rec["out"], rec["t"] = "tp", best[1]
                    hit[best[1]] = k
                else:
                    rec["out"], rec["t"] = "tp_outside", best[1]      # matched a truth outside the region: neither right nor wrong
                continue
            near_used = [(dd, i) for dd, i in ((S.distance(g, px, py, t, cfg), i) for i, t in counted if i in used) if dd < rad[g]]
            grp = [i for _, i in sorted(near_used) if spare[i] > 0]
            if grp:
                spare[grp[0]] -= 1
                rec["out"], rec["near"] = "absorbed_group", grp[0]
                continue
            fp = True
            if near_used:
                rec["out"], rec["near"] = "dup", sorted(near_used)[0][1]
            else:
                cand = sorted((dd, i) for dd, i in ((S.distance(g, px, py, t, cfg), i) for i, t in ign if icap[i] > 0) if dd < rad[g])
                if cand:
                    icap[cand[0][1]] -= 1
                    rec["out"], rec["near"], fp = "absorbed_ignore", cand[0][1], False
            if fp:
                r = math.hypot(px, py)
                if rec["out"] is None:
                    rec["out"] = "fp" if m >= rad[g] else "fp_band"
                elif m < rad[g]:
                    rec["out"] = "fp_band"            # a duplicate inside the band is not counted either
    return {"dets": recs, "truth_hit": hit}


def check_against_match_frame(dets: list, truths: list) -> None:
    ref = S.match_frame(dets, truths, bucket=None)
    tr = traced_match(dets, truths)
    for g in GROUPS:
        a = sorted((round(s, 9), t) for s, t in ref[g])
        # match_frame lists a counted entry for tp (bucket 'all'), and for fp/dup only when m >= radius; dup inside the band is not an entry
        b = sorted((round(r["s"], 9), r["out"] == "tp") for r in tr["dets"] if r["g"] == g and (r["out"] == "tp" or (r["out"] in ("fp", "dup"))))
        assert a == b, (g, a[:5], b[:5])
    assert ref["matched"] == set(tr["truth_hit"]), (ref["matched"], set(tr["truth_hit"]))


# ------------------------------------------------------------------ per-fold context

FOLD_TRACES = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
PATCH_R, PATCH_A = 16, 16           # native cells per decoder token along range and azimuth
RES = 0.0874                        # m per range bin
N_AZ = 1024


class Context:
    """Truths with their label records and the radar-side measurements for one fold's test rows."""

    def __init__(self, fold: str, keys: list, data: Path):
        from bev.cfar_sweeps import MetaStore, Pose
        from detect import gt_build as GB
        assert fold in FOLD_TRACES, fold
        self.fold, self.keys, self.data = fold, keys, data
        bad = GB.verify("det-gt-v1-dev")
        assert not bad, bad
        recs = json.load(open(GB.ROOT / "det-gt-v1-dev" / "boxes.json"))
        want = set(keys)
        self.cands: dict = {}                      # (trace, row) -> every candidate record (any final label), for the false-positive audit
        per: dict = {}
        for b in recs:
            k = (b["trace"], b["row"])
            if k not in want:
                continue
            self.cands.setdefault(k, []).append(b)
            for tr in GB.state(b, b["final"], "S0"):
                per.setdefault(k, ([], []))[0].append(tr)
                per[k][1].append(b)
        self.truth, self.truth_rec = {}, {}
        for k in keys:
            ts, rs = per.get(k, ([], []))
            kept = GB.dedup(ts, rs)
            by = {id(t): b for t, b in zip(ts, rs)}
            self.truth[k] = kept
            self.truth_rec[k] = [by[id(t)] for t in kept]
        ref = GB.truth("det-gt-v1-dev", "S0")      # the scorer's own truth: ours must be identical
        for k in keys[:: max(1, len(keys) // 300)]:
            assert [(t.group, t.kind, round(t.x, 6), round(t.y, 6)) for t in ref[k]] == [(t.group, t.kind, round(t.x, 6), round(t.y, 6)) for t in self.truth[k]], k
        # motion labels (Amendment A): (trace, row, source, src_idx) -> motion
        mj = json.load(open(data / f"results/v4_amend/motion_labels/{fold}.json"))["labels"]
        self.motion = {(m["trace"], m["row"], m["source"], m["src_idx"]): m["motion"] for m in mj}
        self.traces = FOLD_TRACES[fold]
        self._prob, self._cfar, self.pose, self.ts = {}, {}, {}, {}
        for t in self.traces:
            self.ts[t] = np.load(data / "cache/radar_bev/clean" / t / "ts.npy")
            self.pose[t] = Pose(data / "iq1m" / t / "_radar/pose.npz", self.ts[t])
            self._prob[t] = np.load(data / "cache/radar_bev/clean" / t / "prob.npy", mmap_mode="r")
            store = MetaStore(data / "scoreboard_v5/cache/cfar_meta/clean" / t)
            self._cfar[t] = store
        self.Pose, self.MetaStore = Pose, MetaStore

    # -- radar measurements
    @staticmethod
    def cells(x: np.ndarray, y: np.ndarray) -> tuple:
        az = -np.degrees(np.arctan2(y, x))
        ia = np.clip(((az + 90) / 180 * N_AZ).astype(int), 0, N_AZ - 1)
        ir = np.clip((np.hypot(x, y) / RES).astype(int), 0, 255)
        return ia, ir

    def footprint_points(self, t: S.Truth, grow: float = 0.25, step: float = 0.06) -> tuple:
        L, W = max(t.l, 0.3) / 2 + grow, max(t.w, 0.3) / 2 + grow
        if t.group == "vru" and (t.l < 0.3 or t.w < 0.3):
            L = W = 0.5 + grow
        u = np.arange(-L, L + 1e-9, step)
        v = np.arange(-W, W + 1e-9, step)
        uu, vv = np.meshgrid(u, v)
        c, s = math.cos(t.yaw), math.sin(t.yaw)
        return t.x + uu.ravel() * c - vv.ravel() * s, t.y + uu.ravel() * s + vv.ravel() * c

    def map_response(self, trace: str, row: int, x: np.ndarray, y: np.ndarray) -> float:
        """Max GRT clean probability (0..1) over the given points; cells outside the FOV are ignored."""
        ia, ir = self.cells(x, y)
        r = np.asarray(self._prob[trace][row])        # [1024, 256] uint8
        return float(r[ia, ir].max()) / 255.0

    def cfar_counts(self, trace: str, row: int, x: np.ndarray, y: np.ndarray, sweeps: int = 5) -> tuple:
        """(CFAR points of the reference sweep, of `sweeps` ego-compensated sweeps) whose position lies in the point cloud's convex hull of the footprint grid (box test)."""
        from bev.cfar_sweeps import accumulate
        store, pose = self._cfar[trace], self.pose_20hz(trace)
        ref = int(store.frames[min(int(np.searchsorted(store.rts, self.ts[trace][row])), len(store.frames) - 1)])      # radar frame id of cache row `row`
        x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
        out = []
        for sw in (1, sweeps):
            d = accumulate(store, pose, ref, sw)
            out.append(int(((d[:, 0] >= x0) & (d[:, 0] <= x1) & (d[:, 1] >= y0) & (d[:, 1] <= y1)).sum()) if len(d) else 0)
        return tuple(out)

    def pose_20hz(self, trace: str):
        if not hasattr(self, "_p20"):
            self._p20 = {}
        if trace not in self._p20:
            st = self._cfar[trace]
            ts20 = np.full(int(st.frames.max()) + 1, np.nan)
            ts20[st.frames] = st.rts                       # only the frames the CFAR cache holds (the row frame and its previous sweeps)
            self._p20[trace] = self.Pose(self.data / "iq1m" / trace / "_radar/pose.npz", np.where(np.isnan(ts20), -1e18, ts20))
        return self._p20[trace]

    def ego_speed(self, trace: str, row: int) -> float:
        p, n = self.pose[trace], len(self.ts[trace])
        a, b = max(row - 1, 0), min(row + 1, n - 1)
        if not (p.valid[a] and p.valid[b]) or b == a:
            return float("nan")
        return float(math.hypot(p.x[b] - p.x[a], p.y[b] - p.y[a]) / (self.ts[trace][b] - self.ts[trace][a]))

    def world(self, trace: str, row: int, x: float, y: float) -> tuple:
        p = self.pose[trace]
        c, s = math.cos(p.yaw[row]), math.sin(p.yaw[row])
        return p.x[row] + c * x - s * y, p.y[row] + s * x + c * y

    def pose_valid(self, trace: str, row: int) -> bool:
        return bool(self.pose[trace].valid[row])
