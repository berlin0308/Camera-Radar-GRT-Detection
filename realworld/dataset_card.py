"""Dataset card of a frozen real-world label set (det-gt-rw-A-v1): counts, figures and an evaluation-power estimate. CPU only.

  stats    from the frozen set (boxes.json, rows.json; truths through detect.gt_build.truth_from_records, S0, deduplicated) and the
           curated window index -> docs/results/<version>-card.json: per capture, per condition and overall
           (minutes recorded / kept, kept 10 s windows, label windows, frames, 10 s bootstrap blocks, counted pedestrian / vehicle boxes,
           near pedestrians (< 10 m), ignore regions, riders).
  figures  -> docs/results/assets/<version>/*.png: range histogram by class, boxes per frame, class x condition, one example frame per
           condition (camera with GT boxes drawn, and BEV; detect/gt_frame_audit.py views).
  power    evaluation power, not training: the 95 % half-width of the paired 10 s block bootstrap that a set with k blocks would give,
           with the fifth fold (det-gt-v1-dev, seed 0, clean, VRU near, S0) as the variance proxy. For each k: draw k of fifth's blocks
           without replacement (subsets), bootstrap them (multinomial over the k blocks), and take the median half-width over subsets of
           AP for C, C+R-GRT and R-GRT, of near-VRU recall at a fixed threshold (fifth's 0.1 FP / frame point), and of the paired
           difference C+R-GRT - C. Run with IQ1M_DATA = the development data root (data_s4), not the capture root.

  IQ1M_DATA=$CAPSTONE_ROOT/data_s4/realworld_v4 IQ1M_STRIDE=4 envs/grt/bin/python realworld/dataset_card.py stats
  ... realworld/dataset_card.py figures
  IQ1M_DATA=$CAPSTONE_ROOT/data_s4 envs/grt/bin/python realworld/dataset_card.py power --ks 30 40 60 100 150 219
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from realworld.rw_protocol import load as load_protocol  # noqa: E402

VERSION = load_protocol()["version"]          # det-gt-rw-A-v1 unless RW_PROTOCOL names another batch (det-gt-rw-B-v1)
OUT = REPO / "docs/results"
CONDITION = {"2026-10-29": "day", "2026-11-03": "dusk", "2026-11-05": "night",    # docs/designs/realworld-det-labels.md §3
             "2026-11-15": "night"}                                             # batch B (sun 22-28 deg below the horizon)
PLACE = {"2026-10-29.15-49-40": "parking lot (after an indoor start)",
         "2026-10-29.16-12-38": "campus walkways and plaza (walking-figures sculpture lawn, dropped)",
         "2026-10-29.16-27-55": "campus walkways (rig held high, LiDAR 1.37 m)",
         "2026-11-03.17-11-37": "campus walkways and building entrances",
         "2026-11-05.19-11-08": "campus streets and sidewalks (a route not used by day)",
         # batch B (11/15 night clips): from the sender's clip notes (clips.csv) and the frames; no GPS
         "2026-11-15.18-57-12": "arterial road and intersection", "2026-11-15.18-58-16": "street with traffic lights",
         "2026-11-15.19-01-04": "sidewalk to the shopping street", "2026-11-15.19-02-00": "shopping street, crosswalk",
         "2026-11-15.19-04-00": "shopping street sidewalk", "2026-11-15.19-05-04": "side street with restaurants",
         "2026-11-15.19-07-00": "shopping street sidewalk", "2026-11-15.19-08-36": "cross street",
         "2026-11-15.19-10-22": "bank corner, crosswalk", "2026-11-15.19-11-20": "bank-corner intersection (rig stationary)",
         "2026-11-15.19-13-54": "bank-corner intersection (rig low, stationary)", "2026-11-15.19-14-56": "street with moving cars",
         "2026-11-15.19-18-38": "commercial street (person close to the rig)", "2026-11-15.19-19-42": "commercial street sidewalk",
         "2026-11-15.19-21-03": "commercial street sidewalk", "2026-11-15.19-25-15": "4-lane arterial",
         "2026-11-15.19-26-49": "signalized arterial intersection", "2026-11-15.19-28-17": "arterial"}
NEAR_M = 10.0
GROUPS = ("vru", "vehicle")


def cond_of(trace: str) -> str:
    return CONDITION[trace.split("/")[1][:10]]


def conds(traces) -> tuple:
    """The conditions present, in day, dusk, night order (batch A: all three; batch B: night)."""
    have = {cond_of(t) for t in traces}
    return tuple(c for c in ("day", "dusk", "night") if c in have)


def rider_of(b: dict) -> bool:
    """The rider flag of the label that decided the box: his on his items, Claude's on accepted ones."""
    if b["routing"] == "owner":
        return bool((b.get("human") or {}).get("rider"))
    if b["routing"] == "accepted":
        return bool((b.get("claude") or {}).get("rider"))
    return False


def tally(truths: dict, recs: list, blocks: dict, keys: list) -> dict:
    """Pure: counts over the frames `keys` ((trace, row)) of truths {(trace, row): [Truth]} and the records (riders)."""
    c = Counter()
    for k in keys:
        for t in truths[k]:
            if t.kind == "counted":
                c[f"counted_{t.group}"] += 1
                if t.group == "vru" and math.hypot(t.x, t.y) < NEAR_M:
                    c["near_vru"] += 1
            else:
                c[f"ignore_{t.group}"] += 1
        c["empty_frames"] += not truths[k]
    ks = set(keys)
    c["riders"] = sum(1 for b in recs if (b["trace"], b["row"]) in ks and b["final"] == "pedestrian" and rider_of(b))
    c["frames"] = len(keys)
    c["blocks"] = len({blocks[k] for k in keys})
    return dict(c)


def load_frozen():
    from detect.gt_build import ROOT, truth_from_records
    d = ROOT / VERSION
    recs = json.load(open(d / "boxes.json"))
    rows = {t: [int(r) for r in rs] for t, rs in json.load(open(d / "rows.json"))["traces"].items()}
    truths = truth_from_records(recs, "S0", rows)
    return d, recs, rows, truths


def windows(trace: str, rows: list) -> dict:
    """Curated window index of a capture -> recorded / kept window counts and the windows that hold label rows."""
    import csv
    from iq1m_paths import DATA
    from realworld.curate import CURATED
    cap = trace.split("/")[1]
    idx = sorted((r for r in csv.DictReader(open(CURATED / "index.csv")) if r["capture"] == cap), key=lambda r: float(r["t0"]))
    ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "ts.npy")[np.asarray(rows, int)]   # radar time, as the window bounds
    t0 = np.array([float(r["t0"]) for r in idx])
    w = np.searchsorted(t0, ts, side="right") - 1
    return {"recorded_windows": len(idx), "kept_windows": sum(r["keep"] == "True" for r in idx), "label_windows": len(set(w.tolist())),
            "recorded_min": round(len(idx) * 10 / 60, 1), "kept_min": round(sum(r["keep"] == "True" for r in idx) * 10 / 60, 1)}


def cmd_stats(a) -> None:
    from eval.det_rescore import frame_blocks
    d, recs, rows, truths = load_frozen()
    traces = sorted(rows)
    keys = [(t, r) for t in traces for r in rows[t]]
    blocks = frame_blocks(keys, traces)
    man = json.load(open(d / "MANIFEST.json"))
    per = {}
    for t in traces:
        cap = t.split("/")[1]
        hh, mm = cap[11:13], cap[14:16]
        per[cap] = {"date": cap[:10], "start": f"{hh}:{mm}", "condition": cond_of(t), "place": PLACE.get(cap, "CMU campus"),
                    **windows(t, rows[t]), **tally(truths, recs, blocks, [k for k in keys if k[0] == t])}
    by = {c: tally(truths, recs, blocks, [k for k in keys if cond_of(k[0]) == c]) for c in conds(traces)}
    by["all"] = tally(truths, recs, blocks, keys)
    for c in by:
        caps = [p for p in per.values() if c == "all" or p["condition"] == c]
        for f in ("recorded_min", "kept_min", "recorded_windows", "kept_windows", "label_windows"):
            by[c][f] = round(sum(p[f] for p in caps), 1)
        by[c]["captures"] = len(caps)
    rng = {g: [round(math.hypot(x.x, x.y), 2) for k in keys for x in truths[k] if x.kind == "counted" and x.group == g] for g in GROUPS}
    per_frame = {c: [sum(x.kind == "counted" for x in truths[k]) for k in keys if c == "all" or cond_of(k[0]) == c] for c in by}
    out = {"version": VERSION, "frozen_commit": man["commit"], "boxes_sha256": man["outputs"]["boxes.json"], "scoring": "S0",
           "near_m": NEAR_M, "region": {"r_max_m": 22.37, "az_deg": [-55.9, 56.3]}, "per_capture": per, "by_condition": by,
           "frame_audit": man["frame_audit"]["by_condition"], "box_audit": {s: {k: v[k] for k in ("n", "errors", "pass")} for s, v in man["audit"].items()},
           "range_m": rng, "counted_per_frame": per_frame,
           "motion": "not in the labels: no per-object moving / static state is recorded (figure (d) not made)"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{VERSION}-card.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"per_capture": per, "by_condition": by}, indent=1))


def cmd_figures(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = json.load(open(OUT / f"{VERSION}-card.json"))
    A = OUT / "assets" / VERSION
    A.mkdir(parents=True, exist_ok=True)
    col = {"vru": "#d08c00", "vehicle": "#1f78c8"}
    name = {"vru": "pedestrian", "vehicle": "vehicle"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # (a) range histogram
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bins = np.arange(0, 30.5, 1.0)
    for g in GROUPS:
        ax.hist(st["range_m"][g], bins=bins, histtype="step", lw=2, color=col[g], label=f"{name[g]} ({len(st['range_m'][g])})")
    ax.axvline(NEAR_M, color="#555", ls=":", lw=1)
    ax.text(NEAR_M + 0.2, ax.get_ylim()[1] * 0.92, "near < 10 m", fontsize=8, color="#555")
    ax.axvspan(22.37, 30, color="#999", alpha=0.18, lw=0)
    ax.text(22.6, ax.get_ylim()[1] * 0.92, "outside the scored\nregion (≥ 22.37 m)", fontsize=8, color="#555", va="top")
    ax.set_xlim(0, 30)
    ax.set_xlabel("range of the box centre (m)")
    ax.set_ylabel("counted GT boxes")
    ax.set_title(f"{VERSION}: counted boxes by range (S0)", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(A / "range_hist.png", dpi=150)
    plt.close(fig)
    # (b) boxes per frame
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    mx = max(max(v) for v in st["counted_per_frame"].values())
    b = np.arange(0, mx + 2) - 0.5
    cc = {"day": "#e39b2d", "dusk": "#8a63b8", "night": "#2b4a7a"}
    for c in [c for c in ("day", "dusk", "night") if c in st["counted_per_frame"]]:
        v = st["counted_per_frame"][c]
        ax.hist(v, bins=b, histtype="step", lw=2, color=cc[c], label=f"{c} ({len(v)} frames, mean {np.mean(v):.1f})")
    ax.set_xlabel("counted GT boxes in the frame (pedestrian + vehicle)")
    ax.set_ylabel("frames")
    ax.set_title("Boxes per labelled frame", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(A / "boxes_per_frame.png", dpi=150)
    plt.close(fig)
    # (c) class x condition
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    cs = tuple(c for c in ("day", "dusk", "night") if c in st["by_condition"])
    x = np.arange(len(cs))
    for j, g in enumerate(GROUPS):
        v = [st["by_condition"][c].get(f"counted_{g}", 0) for c in cs]
        bars = ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=col[g], label=name[g])
        for r, n in zip(bars, v):
            ax.text(r.get_x() + r.get_width() / 2, n, str(n), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [f"{c}\n{st['by_condition'][c]['frames']} frames" for c in cs])
    ax.set_ylabel("counted GT boxes")
    ax.set_title("Class by condition", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(A / "class_by_condition.png", dpi=150)
    plt.close(fig)
    examples(A)
    print("figures ->", A)


def examples(A: Path) -> None:
    """One frame per condition: the frame with the most counted boxes among frames with both classes if any, else the most boxes."""
    import cv2
    from detect import gt_frame_audit as F
    from detect.camera_labels import LabelCamera
    d, recs, rows, truths = load_frozen()
    rows_by = defaultdict(list)
    cam = LabelCamera()
    for c in conds(rows):
        keys = [(t, r) for t in rows if cond_of(t) == c for r in rows[t]]
        score = lambda k: (all(any(x.group == g and x.kind == "counted" for x in truths[k]) for g in GROUPS),          # noqa: E731
                           sum(x.kind == "counted" for x in truths[k]))
        t, r = max(keys, key=score)
        rows_by[c] = (t, r)
        pairs = F.frame_truths(recs, {t: [r]})[(t, r)]
        lh = json.load(open(F.STAGE / t / "rows.json"))["lidar_height_m"]
        img = cv2.imread(str(F.STAGE / t / f"{r:05d}.jpg"))
        camv = F.camera_view(img, cam, pairs, lh)
        bev = F.bev_view(t, r, pairs, pts_xy=np.load(F.STAGE / t / f"{r:05d}.npz")["bev_xy"])
        h = 720
        camv = cv2.resize(camv, (int(camv.shape[1] * h / camv.shape[0]), h))
        bev = cv2.resize(bev, (int(bev.shape[1] * h / bev.shape[0]), h))
        both = np.hstack([camv, np.full((h, 12, 3), 255, np.uint8), bev])
        cv2.imwrite(str(A / f"example_{c}.png"), cv2.resize(both, (both.shape[1] // 2, h // 2)))
    (A / "examples.json").write_text(json.dumps({c: {"trace": t, "row": r} for c, (t, r) in rows_by.items()}, indent=1))


def halfwidth(vals: np.ndarray) -> float:
    """Half the 95 % percentile interval; resamples where the value is undefined (no near VRU drawn: recall 0 / 0) are left out."""
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if len(v) < 20:
        return float("nan")
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float((hi - lo) / 2)


def count_matched(hw_full: float, n_full: float, n: float) -> float:
    """Pure: the half-width at n near-VRU boxes, scaled from the full proxy as 1 / sqrt(n) (the optimistic bound: it treats boxes
    as independent; batch A has about 5x fifth's near VRU per block, so its boxes cluster more)."""
    return float(hw_full * math.sqrt(n_full / n)) if n > 0 else float("nan")


def cmd_power(a) -> None:
    from eval import det_score as S
    from eval import v5_score as V
    from fusion.dev_split import refuse_final
    recs, _ = V.label_set("det-gt-v1-dev")
    Fo = V.Fold("fifth", recs, "det-gt-v1-dev")
    refuse_final(list(Fo.traces))
    ser = {c: Fo.series(c, 0, "clean", "S0") for c in ("c", "cr_grt", "r_grt")}
    thr = {c: S.threshold_at_fppf(s, S.CFG["fp_per_frame"]) for c, s in ser.items()}
    nb = Fo.nb
    near = float(ser["c"].nt.sum())
    rng = np.random.default_rng(a.seed)
    out = {"proxy": "fifth fold, det-gt-v1-dev, seed 0, clean row, VRU near, S0", "fifth_blocks": nb, "fifth_frames": int(ser["c"].nf.sum()),
           "fifth_near_vru": near, "near_vru_per_block": near / nb, "threshold_0.1fppf_on_fifth_test": thr,
           "full": {c: {"ap": s.value(), "recall": s.recall_at(thr[c]) if thr[c] is not None else None} for c, s in ser.items()},
           "subsets": a.subsets, "resamples": a.resamples, "k": {}}
    for k in a.ks:
        acc = defaultdict(list)
        for _ in range(a.subsets if k < nb else 1):
            pick = rng.choice(nb, size=min(k, nb), replace=False)
            W = np.zeros((a.resamples, nb))
            W[:, pick] = rng.multinomial(len(pick), np.full(len(pick), 1 / len(pick)), size=a.resamples)
            v = {c: np.array([s.value(w) for w in W]) for c, s in ser.items()}
            for c in ser:
                acc[f"ap_{c}"].append(halfwidth(v[c]))
                if thr[c] is not None:
                    acc[f"recall_{c}"].append(halfwidth(np.array([ser[c].recall_at(thr[c], w) for w in W])))
            acc["ap_cr_grt-c"].append(halfwidth(v["cr_grt"] - v["c"]))
            acc["near_vru"].append(float(ser["c"].nt[pick].sum()))
        out["k"][str(k)] = {m: (float(np.nanmedian(x)) if np.isfinite(x).any() else None) for m, x in ((m, np.asarray(x, float)) for m, x in acc.items())}
        print(k, out["k"][str(k)], flush=True)
    card = OUT / f"{VERSION}-card.json"
    if card.exists():
        st = json.load(open(card))["by_condition"]
        full = out["k"][str(max(a.ks))]
        out["count_matched"] = {c: {"near_vru": st[c]["near_vru"], "blocks": st[c]["blocks"],
                                    **{m: count_matched(full[m], full["near_vru"], st[c]["near_vru"]) for m in full if m != "near_vru" and full[m] is not None}}
                                for c in st}
    (OUT / f"{VERSION}-power.json").write_text(json.dumps(out, indent=1, default=float))
    print("->", OUT / f"{VERSION}-power.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["stats", "figures", "power"])
    p.add_argument("--ks", type=int, nargs="*", default=[30, 40, 60, 100, 150, 219])
    p.add_argument("--subsets", type=int, default=20)
    p.add_argument("--resamples", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    {"stats": cmd_stats, "figures": cmd_figures, "power": cmd_power}[a.cmd](a)


if __name__ == "__main__":
    main()
