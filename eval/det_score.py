"""Detection protocol det-v1 scorer (docs/designs/detection-protocol.md §4; constants in configs/det_protocol.yaml).

No model, no GPU, no data access: callers pass detections and truth per frame.

  Det   = (group, score, x, y, l, w, yaw)          one detection, after NMS
  Truth = one GT box or ignore region (see the dataclass)

Matching (§4.1), per frame and class, detections in score order (score, then x, then y, descending, the tie order of
detect.bev_box_head.score):
  1. the unused counted box of its class with the smallest distance below the radius -> TP if that box is in the bucket
     (and the region), else neither;
  2. else, within the radius of a used counted box: a group region with spare capacity absorbs it (neither), otherwise
     it is a duplicate (false positive);
  3. else, the nearest ignore region of its class with capacity left absorbs it (neither, capacity - 1);
  4. else a false positive.
A false positive counts only if the detection's centre is in the bucket and at least the class radius inside the
region (the edge band, where the teacher has no boxes); detections farther than the class radius outside the region
are dropped before matching. Distances: VRU centre to centre, vehicle centre to the GT footprint (0 inside). Strict <.
"""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
GROUPS = ("vru", "vehicle")


def load_cfg(path: Path | None = None) -> dict:
    with open(path or REPO / "configs/det_protocol.yaml") as f:
        return yaml.safe_load(f)


CFG = load_cfg()


@dataclass(frozen=True)
class Truth:
    group: str
    x: float
    y: float
    l: float
    w: float
    yaw: float
    kind: str = "counted"      # "counted" or "ignore"
    cap: int = 0               # counted: extra detections a group region absorbs after its match; ignore: detections it absorbs
    tag: str = ""              # what set the state (occluded, in_vehicle, unclear, unresolved, ...), for reports


def footprint_dist(px: float, py: float, x: float, y: float, l: float, w: float, yaw: float) -> float:
    """Distance from (px, py) to the rotated rectangle (x, y, l, w, yaw); 0 inside or on the edge."""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - x, py - y
    u, v = dx * c + dy * s, -dx * s + dy * c
    return math.hypot(max(abs(u) - l / 2, 0.0), max(abs(v) - w / 2, 0.0))


def radii(cfg: dict = CFG, override: dict | None = None) -> dict:
    r = {g: float(cfg["match"][g]["radius_m"]) for g in GROUPS}
    return {**r, **(override or {})}


def distance(group: str, px: float, py: float, t: Truth, cfg: dict = CFG, centre_only: bool = False) -> float:
    if centre_only or cfg["match"][group]["distance"] == "centre":
        return math.hypot(px - t.x, py - t.y)
    return footprint_dist(px, py, t.x, t.y, t.l, t.w, t.yaw)


def az_deg(x: float, y: float) -> float:
    return -math.degrees(math.atan2(y, x))


def region_margin(x: float, y: float, cfg: dict = CFG) -> float:
    """Signed distance (m) from (x, y) to the region boundary: positive inside, negative outside. The region is the wedge
    az_min < az < az_max (degrees, BEV convention), r < r_max. Distance to an azimuth edge = r sin(angle to it) within
    90 degrees, else r (the sensor is the wedge apex)."""
    rg = cfg["region"]
    r, a = math.hypot(x, y), az_deg(x, y)
    lo, hi, rmax = rg["az_min_deg"], rg["az_max_deg"], rg["r_max_m"]

    def edge(delta_deg: float) -> float:
        d = abs(delta_deg)
        return r * math.sin(math.radians(d)) if d < 90 else r

    if lo < a < hi and r < rmax:
        return min(rmax - r, edge(a - lo), edge(hi - a))
    out = []
    if r >= rmax:
        out.append(r - rmax)
    if a <= lo:
        out.append(edge(lo - a))
    if a >= hi:
        out.append(edge(a - hi))
    return -max(out)


def in_region(x: float, y: float, cfg: dict = CFG) -> bool:
    return region_margin(x, y, cfg) > 0


def bucket_of(cfg: dict, bucket: str) -> tuple:
    lo, hi = cfg["buckets"][bucket]
    return float(lo), float(hi)


def group_cap(l: float, w: float, cfg: dict = CFG) -> int:
    """Extra detections a vehicle group region absorbs after its first match (0 for an ordinary box)."""
    L = max(l, w)
    g = cfg["group_region"]
    return max(int(math.ceil(L / g["per_m"])) - 1, 0) if L >= g["min_len_m"] else 0


def _order(dets: list) -> list:
    return sorted(dets, key=lambda p: (-p[1], -p[2], -p[3]))


def match_frame(dets: list, truths: list, bucket: str = "near", cfg: dict = CFG, radius: dict | None = None, region: bool = True,
                centre_only: bool = False) -> dict:
    """One frame -> {g: [(score, tp)] for counted entries, "n": {g: counted boxes in the bucket}, "absorbed": {g}, "dup": {g},
    "matched": set of truth indices matched as TP, "fp_in_band": {g}}.

    region=False and centre_only=True with radius {vru: 1, vehicle: 2} and only counted truths reproduce bev_box_head.score."""
    rad = radii(cfg, radius)
    lo, hi = bucket_of(cfg, bucket) if bucket else (0.0, math.inf)

    def in_bucket(x, y):
        r = math.hypot(x, y)
        return lo <= r < hi and (not region or in_region(x, y, cfg))

    out = {g: [] for g in GROUPS}
    out.update(n={g: 0 for g in GROUPS}, absorbed={g: 0 for g in GROUPS}, dup={g: 0 for g in GROUPS}, fp_in_band={g: 0 for g in GROUPS}, matched=set())
    for g in GROUPS:
        T = [(i, t) for i, t in enumerate(truths) if t.group == g]
        counted = [(i, t) for i, t in T if t.kind == "counted"]
        ign = [(i, t) for i, t in T if t.kind == "ignore"]
        out["n"][g] = sum(1 for _, t in counted if in_bucket(t.x, t.y))
        used, spare = set(), {i: t.cap for i, t in counted}
        icap = {i: t.cap for i, t in ign}
        for p in _order([d for d in dets if d[0] == g]):
            s, px, py = p[1], p[2], p[3]
            m = region_margin(px, py, cfg) if region else math.inf
            if m < -rad[g] and not any(distance(g, px, py, t, cfg, centre_only) < rad[g] for _, t in counted):
                continue                                    # beyond the edge band and near no GT box: out of scope
            best = None
            for i, t in counted:
                if i in used:
                    continue
                d = distance(g, px, py, t, cfg, centre_only)
                if d < rad[g]:
                    key = (d, math.hypot(px - t.x, py - t.y), i)
                    if best is None or key < best[0]:
                        best = (key, i, t)
            if best is not None:
                _, i, t = best
                used.add(i)
                if in_bucket(t.x, t.y):
                    out[g].append((s, True))
                    out["matched"].add(i)
                continue
            near_used = [(d_, i) for d_, i in ((distance(g, px, py, t, cfg, centre_only), i) for i, t in counted if i in used) if d_ < rad[g]]
            grp = [i for _, i in sorted(near_used) if spare[i] > 0]
            if grp:
                spare[grp[0]] -= 1
                out["absorbed"][g] += 1
                continue
            fp = True
            if near_used:
                out["dup"][g] += 1
            else:
                cand = sorted((d_, i) for d_, i in ((distance(g, px, py, t, cfg, centre_only), i) for i, t in ign if icap[i] > 0) if d_ < rad[g])
                if cand:
                    icap[cand[0][1]] -= 1
                    out["absorbed"][g] += 1
                    fp = False
            if fp:
                r = math.hypot(px, py)
                if lo <= r < hi and m >= rad[g]:
                    out[g].append((s, False))
                elif lo <= r < hi:
                    out["fp_in_band"][g] += 1
    return out


def ap(score: np.ndarray, tp: np.ndarray, n_t: float, wt: np.ndarray | None = None) -> float:
    """101-point interpolated AP (as detect.bev_box_head.score), entries ranked already; wt: weight per entry."""
    wt = np.ones(len(score)) if wt is None else wt
    ctp = np.cumsum(wt * tp)
    rec = ctp / max(n_t, 1e-9)
    prec = ctp / np.maximum(np.cumsum(wt), 1e-9)
    env = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    v = 0.0
    for lv in np.linspace(0, 1, 101):
        i = np.searchsorted(rec, lv)
        v += (env[i] if i < len(env) else 0.0) / 101
    return float(v)


class Series:
    """Ranked entries of one class over many frames, with a block per frame (for the bootstrap)."""

    def __init__(self, n_blocks: int):
        self.nb = n_blocks
        self._rows: list = []
        self.nt = np.zeros(n_blocks)
        self.nf = np.zeros(n_blocks)

    def add(self, entries: list, n: int, block: int, key) -> None:
        """key: a sortable frame key (trace, row); ties across frames go to the larger key, as bev_box_head.score."""
        self.nt[block] += n
        self.nf[block] += 1
        for k, (s, t) in enumerate(entries):
            self._rows.append((s, key, k, t, block))

    def freeze(self) -> "Series":
        keys = sorted({r[1] for r in self._rows})
        rank = {k: i for i, k in enumerate(keys)}
        rows = sorted(self._rows, key=lambda r: (-r[0], -rank[r[1]], r[2]))
        self.sc = np.array([r[0] for r in rows], float)
        self.tp = np.array([r[3] for r in rows], bool)
        self.b = np.array([r[4] for r in rows], int)
        return self

    def value(self, w: np.ndarray | None = None) -> float:
        wb = np.ones(self.nb) if w is None else np.asarray(w, float)
        return ap(self.sc, self.tp, float((wb * self.nt).sum()), wb[self.b] if len(self.b) else np.zeros(0))

    def recall_at(self, t: float, w: np.ndarray | None = None) -> float:
        wb = np.ones(self.nb) if w is None else np.asarray(w, float)
        m = (self.sc >= t) & self.tp
        n = float((wb * self.nt).sum())
        return float((wb[self.b[m]]).sum() / n) if n > 0 else float("nan")

    def fp_per_frame(self, t: float, w: np.ndarray | None = None) -> float:
        wb = np.ones(self.nb) if w is None else np.asarray(w, float)
        m = (self.sc >= t) & ~self.tp
        nf = float((wb * self.nf).sum())
        return float(wb[self.b[m]].sum() / nf) if nf > 0 else float("nan")


def threshold_at_fppf(val: Series, target: float):
    """§4.3: the lowest distinct validation score t with FP per frame (all frames, empty ones included) <= target; None if never.
    One pass: entries are sorted by score descending, so the FP count at threshold t is a prefix sum up to t's last entry."""
    nf = float(val.nf.sum())
    if not len(val.sc) or nf <= 0:
        return None
    fp = np.cumsum(~val.tp)
    last = np.r_[val.sc[1:] != val.sc[:-1], True]          # the last entry of each distinct score
    ok = (fp[last] / nf) <= target
    if not ok[0]:
        return None
    stop = np.argmin(ok) if not ok.all() else len(ok)      # FP per frame only grows as t falls
    return float(val.sc[last][stop - 1])


def fppf_report(val: Series, test: Series, cfg: dict = CFG) -> dict:
    t = threshold_at_fppf(val, cfg["fp_per_frame"])
    if t is None:
        return {"thr": None, "recall": None, "test_fppf": None, "status": "n/a"}
    f = test.fp_per_frame(t)
    lo, hi = cfg["fp_transfer_band"]
    return {"thr": t, "recall": test.recall_at(t), "test_fppf": f, "status": "ok" if lo <= f <= hi else "not transferable"}


def blocks_of(ts: np.ndarray, t0: float, block_s: float = CFG["bootstrap"]["block_s"]) -> np.ndarray:
    """§4.8: block = floor((lidar_ts - first ts of the trace) / 10 s)."""
    return np.floor((np.asarray(ts, float) - t0) / block_s).astype(int)


def boot_weights(n_blocks: int, cfg: dict = CFG, n: int | None = None, seed: int | None = None) -> np.ndarray:
    """[resamples, n_blocks] multinomial block weights, seeded; the same matrix for every series of a comparison."""
    b = cfg["bootstrap"]
    rng = np.random.default_rng(b["seed"] if seed is None else seed)
    n = b["resamples"] if n is None else n
    return rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n).astype(float)


def ci(x: np.ndarray, cfg: dict = CFG) -> list:
    lo, hi = np.percentile(np.asarray(x, float), cfg["bootstrap"]["ci"])
    return [float(lo), float(hi)]


def paired(a: Series, b: Series, W: np.ndarray, cfg: dict = CFG) -> dict:
    """AP(a) - AP(b) with its paired block-bootstrap CI (same weights for both)."""
    d = np.array([a.value(w) - b.value(w) for w in W])
    return {"diff": a.value() - b.value(), "ci": ci(d, cfg), "a": a.value(), "b": b.value()}


def skill(m: Series, prior: Series, W: np.ndarray, cfg: dict = CFG) -> dict:
    """SS_AP = (AP - AP_prior) / (1 - AP_prior), the ratio recomputed per resample; None if AP_prior >= max_ap_for_skill."""
    p = prior.value()
    if p >= cfg["prior"]["max_ap_for_skill"]:
        return {"ss": None, "ci": None, "ap_prior": p}
    v = [(m.value(w) - prior.value(w)) / max(1 - prior.value(w), 1e-9) for w in W]
    return {"ss": (m.value() - p) / (1 - p), "ci": ci(np.array(v), cfg), "ap_prior": p}


def nms(dets: list, radius: dict) -> list:
    """Greedy distance NMS per class (radius 0 = keep as decoded); the same rule as detect.head_v3.nms."""
    out = []
    for g in GROUPS:
        kept = []
        for p in sorted((p for p in dets if p[0] == g), key=lambda p: -p[1]):
            if radius[g] <= 0 or all(math.hypot(p[2] - q[2], p[3] - q[3]) >= radius[g] for q in kept):
                kept.append(p)
        out += kept
    return out
