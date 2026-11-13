"""Protocol v5 recipe gate, validation rows and power step (docs/designs/v5-detection-first.md sections 3.1 and 10). CPU only, no model.

Validation rows (3.1): det-v1's labelled validation shard rows of the fold (detect.gt_candidates.val_label_rows: the v3.1 validation rows with an OpenBox frame,
minus the test label rows) inside the fold's v5 fusion validation frames: per trace fifth 407, shadyside.central 462, ptbreeze.back 316 (ptbreeze.out has none:
its validation rows lie on the test label grid). Fold fifth validates on central + ptbreeze.back (778 rows), central on fifth + ptbreeze.back (723), ptbreeze on
fifth + central (869). Threshold, NMS radius and the prior's K are chosen on these rows only; `forward_rows()` is the subset a v5 validation forward runs.

Gate (3.1, fixed): after C, C+R-GRT and C+R-CFAR are trained on fifth and forwarded on the validation rows, each column's validation VRU-near AP (S0) must be at
least the no-sensor prior's validation VRU-near AP + 0.05; otherwise one repair round from the closed list needs Po-Lin's OK. "Radar not used": neither fusion
column beats C by 0.05 on validation VRU-near AP -> D1 NOT DECIDED; nothing is repaired silently.

Power step (10): before any v5 AP, the paired block-bootstrap CI half-width h of VRU near clean (S0) per fold from the legacy heads' stored boxes (det-v1 A6),
for the head pairs closest to D1 (two C+R heads on one camera: CAPRA (raa_rc) vs GRLF (ralf_rc)) and the det-v1 A6 pairs against R. A fold with h > 0.05 is
labelled "underpowered" (configs/v5_detection.yaml power_step); nothing else changes automatically.

Labels: `--version provisional:ignore` (working labels, PROVISIONAL) until det-gt-v1-dev is frozen; a frozen version must verify (detect.gt_build.verify).
  python -m sbev.gate_v5 rows
  python -m sbev.gate_v5 prior --version provisional:ignore
  python -m sbev.gate_v5 power --version provisional:ignore
  python -m sbev.gate_v5 gate --version det-gt-v1-dev        # after C, C+R-GRT, C+R-CFAR are trained on fifth and forwarded on validation
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from eval import det_score as S  # noqa: E402

V5 = yaml.safe_load(open(REPO / "configs/v5_detection.yaml"))
MARGIN = V5["claims"]["margin_ap"]                          # 0.05: the gate's "prior + 0.05" and the radar-not-used margin
UNDERPOWERED_H = V5["power_step"]["underpowered_label_if_h_above"]
FOLD_TRACES = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
GATE_COLUMNS = ("c", "cr_grt", "cr_cfar")
POWER_PAIRS = (("raa_rc", "ralf_rc"), ("raa_rc", "r"), ("ralf_rc", "r"))


def val_rows_v5(fold: str) -> dict:
    """{trace: sorted rows}: labelled det-v1 validation rows inside the fold's v5 fusion validation frames."""
    from detect.gt_candidates import val_label_rows
    from sbev.data import items_of
    _, val, _ = items_of(fold)
    fr = {}
    for t, r, _s in val:
        fr.setdefault(t, set()).add(int(r))
    out = {}
    for t in sorted(fr):
        lab = set(int(r) for r in val_label_rows(t)[0])
        rows = sorted(fr[t] & lab)
        if rows:
            out[t] = rows
    return out


def forward_rows(fold: str) -> dict:
    """The rows a v5 validation forward runs (= val_rows_v5; sbev/forward.py --split val would otherwise run every clean validation frame)."""
    return val_rows_v5(fold)


def records(version: str) -> list:
    from detect.gt_build import ROOT, provisional_records, verify
    if version.startswith("provisional:"):
        return provisional_records(version.split(":", 1)[1])
    bad = verify(version)
    if bad:
        raise SystemExit(f"label set {version} does not verify: {bad}")
    return json.load(open(ROOT / version / "boxes.json"))


def val_truth(fold: str, version: str, scoring: str = "S0") -> tuple:
    """-> (truth {(trace, row): [Truth]}, keys, blocks, n_blocks) on the fold's v5 validation rows."""
    from detect.gt_build import truth_from_records
    from eval.det_rescore import frame_blocks
    rows = val_rows_v5(fold)
    truth = truth_from_records(records(version), scoring, rows)
    keys = [(t, r) for t in rows for r in rows[t]]
    blocks = frame_blocks(keys, sorted(rows))
    return truth, keys, blocks, max(blocks.values()) + 1


def prior(fold: str, version: str) -> dict:
    """The no-sensor prior on the fold's validation rows: K per class chosen there by VRU / vehicle near AP (detect.prior_detector), its AP, and the gate bar."""
    from detect import prior_detector as PD
    from eval.det_rescore import series_of
    truth, keys, blocks, nb = val_truth(fold, version)
    c = PD.counts(fold)
    k = PD.select_k(c, keys, truth, blocks, nb)
    d = PD.detections(c, k)
    ser = series_of([(t, r, d) for t, r in keys], truth, blocks, nb, "near")
    ap = {g: ser[g].value() for g in S.GROUPS}
    return {"fold": fold, "version": version, "val_rows": {t: len(r) for t, r in val_rows_v5(fold).items()}, "k": k,
            "prior_val_near_ap": ap, "gate_bar_vru_near_ap": ap["vru"] + MARGIN,
            "counted_val_near": {g: float(ser[g].nt.sum()) for g in S.GROUPS}}


def column_ap(dets: dict, truth: dict, keys: list, blocks: dict, nb: int, radius: dict) -> dict:
    """dets {(trace, row): [(group, score, x, y)]} (pre-NMS) -> {group: Series} after NMS at `radius` (metres per class)."""
    from eval.det_rescore import series_of
    frames = [(t, r, S.nms([(g, s, x, y, 0.5, 0.5, 0.0) for g, s, x, y in dets.get((t, r), [])], radius)) for t, r in keys]
    return series_of(frames, truth, blocks, nb, "near")


def choose_nms(dets: dict, truth: dict, keys: list, blocks: dict, nb: int) -> dict:
    """Per class, the NMS radius of configs/v5_detection.yaml nms_radius_grid_m with the highest validation near AP (ties: the smaller radius)."""
    grid = V5["network"]["decode"]["nms_radius_grid_m"]
    best = {}
    for g in S.GROUPS:
        sc = [(column_ap(dets, truth, keys, blocks, nb, {h: (r if h == g else 0.0) for h in S.GROUPS})[g].value(), -r, r) for r in grid[g]]
        best[g] = max(sc)[2]
    return best


def val_dets(column: str, seed: int, fold: str) -> dict:
    """{(trace, row): [(group, score, x, y)]} pre-NMS, from sbev/forward_v5.py's det/<column>/val_clean/<trace>/det.npz on the fold's v5 validation rows;
    refuses a missing file or row."""
    from sbev.det_decode import load_det
    from sbev.forward_v5 import det_path
    out = {}
    for t, rows in val_rows_v5(fold).items():
        p = det_path(column, seed, "val_clean", t)
        if not p.exists():
            raise SystemExit(f"{p}: no validation detections")
        d = load_det(p)
        missing = [r for r in rows if r not in d]
        if missing:
            raise SystemExit(f"{p}: {len(missing)} validation rows missing")
        out.update({(t, r): d[r] for r in rows})
    return out


def gate_from_dets(fold: str, version: str, seed: int = 0) -> dict:
    """The recipe gate read from the validation forwards: per gate column the NMS radius chosen on validation, its validation VRU-near AP (S0), then gate()."""
    truth, keys, blocks, nb = val_truth(fold, version)
    pr = prior(fold, version)
    nms, ap = {}, {}
    for c in GATE_COLUMNS:
        d = val_dets(c, seed, fold)
        nms[c] = choose_nms(d, truth, keys, blocks, nb)
        ap[c] = column_ap(d, truth, keys, blocks, nb, nms[c])["vru"].value()
    return {"fold": fold, "version": version, "seed": seed, "nms": nms, **gate(ap, pr["prior_val_near_ap"]["vru"])}


def gate(val_ap: dict, prior_ap: float) -> dict:
    """val_ap {column: validation VRU-near AP (S0)} for c, cr_grt, cr_cfar -> the fixed rule of section 3.1."""
    missing = [c for c in GATE_COLUMNS if c not in val_ap]
    if missing:
        raise ValueError(f"gate needs {missing}")
    bar = prior_ap + MARGIN
    per = {c: {"ap": val_ap[c], "bar": bar, "pass": bool(val_ap[c] >= bar)} for c in GATE_COLUMNS}
    radar_not_used = not any(val_ap[c] - val_ap["c"] >= MARGIN for c in ("cr_grt", "cr_cfar"))
    ok = all(p["pass"] for p in per.values())
    return {"columns": per, "prior_ap": prior_ap, "pass": ok, "radar_not_used": radar_not_used,
            "next": ("D1 NOT DECIDED (radar not used by the network)" if radar_not_used else "proceed") if ok else
                    "one repair round from the closed list (pos_weight x2 / x4, centre sigma x0.5 / x1.5, 40,000 steps), applied to every column; needs Po-Lin's OK (up to 39 GPU-h)"}


def power(version: str) -> dict:
    """Paired CI half-width h, VRU near clean, S0, per fold and seed, for POWER_PAIRS of the legacy item-11 heads on the det-v1 label rows."""
    from detect.gt_build import truth_from_records
    from detect.gt_candidates import label_rows_with_teacher
    from eval.det_rescore import frame_blocks, load_raw, series_of
    from iq1m_paths import DATA
    recs = records(version)
    out = {"version": version, "what": "PROXY: legacy OpenBox-trained heads (not v5 networks), det-v1 label rows, clean, VRU [0, 10) m, S0", "folds": {}}
    for fold, traces in FOLD_TRACES.items():
        rows = {t: [int(r) for r in label_rows_with_teacher(t)[0]] for t in traces}
        truth = truth_from_records([b for b in recs if b["trace"] in traces], "S0", rows)
        keys = [(t, r) for t in traces for r in rows[t]]
        blocks = frame_blocks(keys, traces)
        nb = max(blocks.values()) + 1
        W = S.boot_weights(nb)
        sers = {}
        for m in sorted({x for p in POWER_PAIRS for x in p}):
            for seed in (0, 1):
                run = f"head_{m}_{fold}_s{seed}"
                j = DATA / "results/det3d" / f"{run}.json"
                if not j.exists():
                    continue
                sel = json.load(open(j))["selection"]["head"]
                frames = []
                for t in traces:
                    rr, bx = load_raw(run, "clean", t)
                    have = dict(zip(rr, bx))
                    frames += [(t, r, S.nms(have[r], {g: sel[g]["nms"] for g in S.GROUPS})) for r in rows[t] if r in have]
                sers[(m, seed)] = series_of(frames, truth, blocks, nb, "near")["vru"]
        f = out["folds"][fold] = {"frames": len(keys), "blocks": nb, "counted_vru_near": float(next(iter(sers.values())).nt.sum()) if sers else None, "pairs": {}}
        hs = []
        for a, b in POWER_PAIRS:
            for seed in (0, 1):
                if (a, seed) in sers and (b, seed) in sers:
                    p = S.paired(sers[(a, seed)], sers[(b, seed)], W)
                    h = (p["ci"][1] - p["ci"][0]) / 2
                    f["pairs"][f"{a}-{b}|s{seed}"] = {"diff": p["diff"], "ci": p["ci"], "h": h}
                    hs.append(h)
        primary = [v["h"] for k, v in f["pairs"].items() if k.startswith("raa_rc-ralf_rc")]
        f["h_primary_proxy"] = float(np.mean(primary)) if primary else None
        f["h_range"] = [float(min(hs)), float(max(hs))] if hs else None
        f["underpowered"] = bool(f["h_primary_proxy"] is not None and f["h_primary_proxy"] > UNDERPOWERED_H)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["rows", "prior", "power", "gate"])
    ap.add_argument("--version", default="provisional:ignore")
    ap.add_argument("--out", help="JSON path")
    a = ap.parse_args()
    if a.what == "rows":
        res = {f: {t: len(r) for t, r in val_rows_v5(f).items()} for f in FOLD_TRACES}
    elif a.what == "gate":
        res = gate_from_dets("fifth", a.version)
    elif a.what == "prior":
        res = {f: prior(f, a.version) for f in FOLD_TRACES}
    else:
        res = power(a.version)
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()
