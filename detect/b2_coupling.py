"""det-v1 B2: coupling check (docs/designs/detection-protocol.md §7.3). Fold fifth, seed 0, methods R and CAPRA (R+C).

Does training the detection head on the camera teacher (OpenBox, the legacy item-11 heads) instead of the LiDAR-only VoxelNeXt boxes
change what Table 5 says? Same head architecture and recipe (detect/head_v3: 8,000 steps, batch 32, AdamW 1e-3, bf16), two changes
only: the training target (VoxelNeXt boxes) and the training frames (every 2nd train-split row of GRT's 35 traces, drawn uniformly).
Both the legacy and the new head of a method read the identical maps on the scored rows, so their AP difference is the target's.
Scored on the PROVISIONAL det-v1 labels (queue items as ignore regions); a frozen label set re-scores later.

  rows      the training rows -> labels/det_gt/work/b2_train_rows.json (for run_det_v1_vxn.sh: VXN_ROWS_FILE, VXN_NAME=voxelnext_detv1_train)
  train     --method r | raa_rc: maps, VoxelNeXt targets, the head, NMS radius by validation AP -> results/det_v1/b2/<run>/
  score     legacy and new heads of both methods on fifth's label rows -> results/det_v1/b2/b2_report.{json,md}
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

FOLD, SEED, TEST = "fifth", 0, "outdoor/fifth"
OUT = DATA / "results/det_v1/b2"
ROWS_FILE = DATA / "labels/det_gt/work/b2_train_rows.json"
VXN_NAME = "voxelnext_detv1_train"
RUN = {"r": "b2_head_r_fifth_s0", "raa_rc": "b2_head_raa_rc_fifth_s0"}
LEGACY = {"r": DATA / "results/fusion/head_r_fifth_s0", "raa_rc": DATA / "results/fusion/head_raa_rc_fifth_s0"}


def grt_traces() -> list:
    from fusion.dev_split import refuse_final
    from scripts.t2_scale_assign import grt_train
    return refuse_final(grt_train())


def train_rows() -> dict:
    out = {}
    for t in grt_traces():
        d = np.load(DATA / "cache/t2_scale/assign" / f"{t}.npz")
        rows = np.sort(d["rows"][d["split"] == "train"])
        out[t] = [int(r) for r in rows[::2]]
    return out


def cmd_rows(a) -> None:
    rows = train_rows()
    json.dump(rows, open(ROWS_FILE, "w"))
    print(len(rows), "traces,", sum(len(v) for v in rows.values()), "rows ->", ROWS_FILE)


def vxn_targets(trace: str, rows: list) -> dict:
    """row -> [(group, x, y, l, w, yaw)]: VoxelNeXt boxes (det_teacher groups and thresholds), in the region, 1 ms row match."""
    from detect.gt_candidates import CFG as GC, rows_of_frames
    from detect.run_lidar_detector import CLASSES
    c = GC["candidates"]
    group = {k: g for g, ks in c["vxn_groups"].items() for k in ks}
    d = dict(np.load(DATA / "cache/det" / VXN_NAME / trace / "det.npz"))
    lts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    frow = dict(zip(d["frames"].tolist(), rows_of_frames(d["frame_ts"], lts, c["frame_tolerance_s"]).tolist()))
    cls = np.array(CLASSES)[d["labels"] - 1]
    out = {r: [] for r in rows}
    for k in range(len(d["scores"])):
        r = frow.get(int(d["frame"][k]), -1)
        if r not in out or cls[k] not in group or d["scores"][k] < c["vxn_thresh"][cls[k]]:
            continue
        b = d["boxes"][k]
        if S.in_region(float(b[0]), float(b[1])):
            out[r].append((group[cls[k]], float(b[0]), float(b[1]), float(b[3]), float(b[4]), float(b[6])))
    return out


def radar_maps(items: list) -> np.ndarray:
    """head_v3's R input: GRT clean prob, pooled max over 4 azimuth columns, uint8 [N, 256, 256]."""
    from detect.head_v3 import NA, NR, POOL
    mm, res = {}, []
    for t, r in items:
        if t not in mm:
            mm[t] = np.load(DATA / "cache/radar_bev/clean" / t / "prob.npy", mmap_mode="r")
        res.append(np.asarray(mm[t][r]).reshape(NA, POOL, NR).max(1))
    return np.stack(res)


def capra_model(dev: str):
    import torch

    from fusion.token_adapter import TokenAdapter, load_unpatch
    m = TokenAdapter(load_unpatch(dev)).to(dev)
    m.load_state_dict(torch.load(DATA / "scoreboard_v31/runs/raa_rc_fifth_s0/adapter.pt", map_location=dev), strict=False)
    return m.eval()


def capra_train_maps(items: list, dev: str) -> np.ndarray:
    """The legacy head's training input, from the v3.1 adapter: fusion.raa_protocol.clean_maps (clean radar and camera, pooled uint8)."""
    import torch

    from fusion.raa_protocol import V2Src, clean_maps
    srcs = {t: V2Src(t) for t in {t for t, _ in items}}
    with torch.no_grad():
        return clean_maps("rc", capra_model(dev), srcs, [(t, r, "clean") for t, r in items], dev)


def stored_maps(method: str, split: str, trace: str, rows: list) -> np.ndarray:
    """Scored rows: maps from the v3.1 store (CAPRA CR clean logits -> sigmoid -> full grid, 0 outside the FOV -> pooled), or R's prob."""
    if method == "r":
        return radar_maps([(trace, r) for r in rows])
    from detect.head_v3 import NA, NR, POOL
    from scoreboard.defs import to_full
    from scoreboard.load import logits
    want, got = set(rows), {}
    key = None if split != "test" else "clean"
    for r, ts, lv in logits("raa_rc", "CR", key, FOLD, SEED, trace, split=split):
        if int(r) in want:
            p = to_full(1 / (1 + np.exp(-np.asarray(lv, np.float32))))     # sigmoid first: outside the FOV stays 0, not 0.5
            got[int(r)] = (np.clip(p, 0, 1) * 255).round().astype(np.uint8).reshape(NA, POOL, NR).max(1)
    missing = [r for r in rows if r not in got]
    assert not missing, f"{len(missing)} rows without stored logits in {split}/{trace}"
    return np.stack([got[r] for r in rows])


def boxes_of(head, maps: np.ndarray, dev: str) -> list:
    import torch

    from detect.head_v3 import head_boxes
    return head_boxes(head, torch.from_numpy(maps), 64)


def load_head(path: Path, dev: str):
    import torch

    from detect.head_v3 import Head
    h = Head(1).to(dev)
    h.load_state_dict(torch.load(path / "head.pt", map_location=dev))
    return h.eval()


def provisional():
    from detect.gt_build import provisional_records, truth_from_records
    from detect.gt_candidates import label_rows_with_teacher, val_label_rows
    from detect.prior_detector import val_shard_rows
    recs = provisional_records("ignore")
    traces = sorted({b["trace"] for b in recs})
    rows = {t: sorted({int(r) for r in label_rows_with_teacher(t)[0]} | {int(r) for r in val_label_rows(t)[0]}) for t in traces}   # empty frames included
    return truth_from_records(recs, "S0", rows), val_shard_rows(FOLD)


def series(dets_by_frame: dict, truth: dict, keys: list, blocks: dict, nb: int, nms_r: dict, bucket: str = "near") -> dict:
    ser = {g: S.Series(nb) for g in S.GROUPS}
    for k in keys:
        m = S.match_frame(S.nms(dets_by_frame[k], nms_r), truth[k], bucket)
        for g in S.GROUPS:
            ser[g].add(m[g], m["n"][g], blocks[k], k)
    return {g: s.freeze() for g, s in ser.items()}


def cmd_train(a) -> None:
    import detect.head_v3 as HV
    import fusion.token_adapter_scale as TAS
    dev = a.device
    out = OUT / RUN[a.method]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = json.load(open(ROWS_FILE))
    items, boxes = [], []
    for t, rs in rows.items():
        tg = vxn_targets(t, rs)
        for r in rs:
            items.append((t, r))
            boxes.append(tg[r])
    maps = radar_maps(items) if a.method == "r" else capra_train_maps(items, dev)
    TAS.scenario_sampler = lambda its, n, seed: np.random.default_rng(seed).integers(len(its), size=n)   # uniform draws (no scenarios here)
    head = HV.train_head(maps, boxes, [(t, r, "clean") for t, r in items], SEED, out, dev)
    del maps
    # NMS radius per class by validation AP (§4.3), on the fold's labelled validation shard rows, provisional labels
    truth, val = provisional()
    keys = [(t, r) for t in sorted(val) for r in sorted(val[t]) if (t, r) in truth]
    split_maps = {}
    for t in sorted(val):
        rs = [r for tt, r in keys if tt == t]
        split_maps[t] = dict(zip(rs, stored_maps(a.method, "val_clean", t, rs))) if a.method != "r" else dict(zip(rs, radar_maps([(t, r) for r in rs])))
    dets = {}
    for t in split_maps:
        rs = list(split_maps[t])
        for r, b in zip(rs, boxes_of(head, np.stack([split_maps[t][r] for r in rs]), dev)):
            dets[(t, r)] = b
    from eval.det_rescore import frame_blocks
    blocks = frame_blocks(keys, sorted(val))
    nb = max(blocks.values()) + 1
    sel = {}
    for g in S.GROUPS:
        best = max(((series(dets, truth, keys, blocks, nb, {h: (rad if h == g else 0.0) for h in S.GROUPS})[g].value(), rad)
                    for rad in S.CFG["nms_grid"][g]), key=lambda x: (x[0], -x[1]))
        sel[g] = {"nms": best[1], "val_ap": best[0]}
    json.dump({"method": a.method, "target": "voxelnext (LiDAR only)", "train_frames": len(items), "train_traces": len(rows),
               "val_frames": len(keys), "selection": sel, "seconds": time.time() - t0, "labels": "provisional (pre-review, pre-audit)"},
              open(out / "selection.json", "w"), indent=1)
    print(json.dumps(sel), f"{time.time() - t0:.0f} s", flush=True)


def cmd_score(a) -> None:
    dev = a.device
    truth, _ = provisional()
    from detect.gt_candidates import label_rows_with_teacher
    rows = [int(r) for r in label_rows_with_teacher(TEST)[0]]
    keys = [(TEST, r) for r in rows]
    from eval.det_rescore import frame_blocks
    blocks = frame_blocks(keys, [TEST])
    nb = max(blocks.values()) + 1
    W = S.boot_weights(nb)
    res, sers = {}, {}
    for m in ("r", "raa_rc"):
        maps = stored_maps(m, "test", TEST, rows)
        for which, path in (("legacy", LEGACY[m]), ("vxn", OUT / RUN[m])):
            head = load_head(path, dev)
            nms_r = ({g: json.load(open(path / "selection.json"))["head"][g]["nms"] for g in S.GROUPS} if which == "legacy"
                     else {g: json.load(open(path / "selection.json"))["selection"][g]["nms"] for g in S.GROUPS})
            dets = dict(zip(keys, boxes_of(head, maps, dev)))
            s = series(dets, truth, keys, blocks, nb, nms_r)
            for g in S.GROUPS:
                sers[(m, which, g)] = s[g]
                res[f"{m}/{which}/{g}"] = {"ap": s[g].value(), "ci": S.ci(np.array([s[g].value(w) for w in W])), "nms": nms_r[g]}
    comp = {}
    for g in S.GROUPS:
        for m in ("r", "raa_rc"):
            comp[f"{m}: vxn - legacy / {g}"] = S.paired(sers[(m, "vxn", g)], sers[(m, "legacy", g)], W)
        for which in ("legacy", "vxn"):
            comp[f"raa_rc - r ({which} heads) / {g}"] = S.paired(sers[("raa_rc", which, g)], sers[("r", which, g)], W)
    rep = {"what": "B2 coupling check, fold fifth, seed 0, PROVISIONAL labels (queue items ignored)", "frames": len(keys), "blocks": nb,
           "ap_near": res, "paired": comp}
    json.dump(rep, open(OUT / "b2_report.json", "w"), indent=1)
    L = ["# B2 coupling check (fold fifth, seed 0)", "", "PROVISIONAL: det-v1 working labels before review and audit; queue items are ignore regions. "
         "Legacy heads trained on OpenBox (item 11); new heads trained on VoxelNeXt boxes of GRT's 35 traces. Both heads of a method read identical maps. "
         "AP in [0, 10) m, clean, 95 % 10 s block bootstrap.", "", "| method | class | legacy (OpenBox) | new (VoxelNeXt) | new − legacy |", "|---|---|---|---|---|"]
    for m, mn in (("r", "R"), ("raa_rc", "CAPRA (R+C)")):
        for g in S.GROUPS:
            lg, nw, d = res[f"{m}/legacy/{g}"], res[f"{m}/vxn/{g}"], comp[f"{m}: vxn - legacy / {g}"]
            L.append(f"| {mn} | {g} | {lg['ap']:.3f} [{lg['ci'][0]:.2f}, {lg['ci'][1]:.2f}] | {nw['ap']:.3f} [{nw['ci'][0]:.2f}, {nw['ci'][1]:.2f}] | "
                     f"{d['diff']:+.3f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] |")
    L += ["", "| ranking question | legacy heads | new heads |", "|---|---|---|"]
    for g in S.GROUPS:
        a_, b_ = comp[f"raa_rc - r (legacy heads) / {g}"], comp[f"raa_rc - r (vxn heads) / {g}"]
        L.append(f"| CAPRA (R+C) − R, {g} | {a_['diff']:+.3f} [{a_['ci'][0]:+.2f}, {a_['ci'][1]:+.2f}] | {b_['diff']:+.3f} [{b_['ci'][0]:+.2f}, {b_['ci'][1]:+.2f}] |")
    (OUT / "b2_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["rows", "train", "score"])
    ap.add_argument("--method", choices=["r", "raa_rc"], default="r")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    {"rows": cmd_rows, "train": cmd_train, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
