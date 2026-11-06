"""Read-only access to the scoreboard store (data dictionary: docs/scoreboard-data.md). Needs no environment variable and no GPU.

  from scoreboard.load import records, skill, logits, residual
  records("raa_rc", "CR", "mud_s3", "ptbreeze", seed=0)                      # per-frame DataFrame
  records("raa_rc", "CR", "mud_s3", "ptbreeze", seed=0, op="stored")          # the existing metrics.npz, every GT row
  skill("raa_rc", "CR", "mud_s3", "ptbreeze", seed=0)                        # SS_CD, SS_F and CIs against the selected fixed maps
  for row, ts, lv in logits("raa_rc", "CR", "mud_s3", "ptbreeze", 0, "bike/ptbreeze.back"): ...

  python -m scoreboard.load records --method raa_rc --mode CR --row mud_s3 --fold ptbreeze --seed 0 --columns chamfer_m f05 --head 5
  python -m scoreboard.load skill --method raa_rc --mode CR --row mud_s3 --fold ptbreeze --seed 0
  python -m scoreboard.load shards --kind logits | head
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scoreboard.defs import DATA, FOLDS, ROOT, SEEDS, dequantise, dev_only, input_key, nc_derived, normal_fold, radar_key, reference_only, single_key
from scoreboard.store import LogitReader

SINGLE = ("R", "C", "L", "rcfar")
OPS = ("r1", "fmax", "own", "stored", "swap", "cdmin", "r1old")


def _pd():
    import pandas as pd
    return pd


def _frame(path: Path, columns=None) -> "object":
    z = np.load(path)
    cols = [str(c) for c in z["columns"]]
    use = cols if columns is None else list(columns)
    pd = _pd()
    rec = z["rec"]       # an NpzFile decompresses on every access
    data = {c: rec[:, cols.index(c)] for c in use}
    for extra in ("trace", "scen"):
        if extra in z:
            data[extra] = z[extra].astype(str)
    data["frame"], data["ts"] = z["row"], z["ts"]
    return pd.DataFrame(data)


def record_path(method: str, mode: str, row: str, fold: str, seed: int | None, trace: str, split: str = "test", op: str = "r1", root: Path | None = None) -> Path:
    """`root`: another store than SCOREBOARD_ROOT's, read only (protocol v3.1 reads the old store's fixed maps and R, C, L)."""
    ROOT = root or globals()["ROOT"]
    t = trace.replace("/", "_")
    if split.startswith("val"):             # row is ignored here: records() filters by the frame's scenario afterwards
        view = split[4:]
        if method in SINGLE:
            return ROOT / "records" / split / fold / f"{method}__own" / f"{view}__{t}.npz"
        if method == "grt":
            return ROOT / "records" / split / fold / f"grt__{op}" / f"{view}__{t}.npz"
        return ROOT / "records" / split / fold / f"s{seed}" / f"{method}_{mode}__{op}" / f"{view}__{t}.npz"
    if method in SINGLE:
        return ROOT / "records" / split / fold / f"{method}__{single_key(method, row)}__{t}.npz"
    if method == "grt":
        return ROOT / "records" / split / fold / f"grt__{op}" / f"{radar_key(input_key(row, 'R'))}__{t}.npz"
    return ROOT / "records" / split / fold / f"s{seed}" / f"{method}_{mode}__{op}" / f"{input_key(row, mode)}__{trace.replace('/', '_')}.npz"


def _attach(df, method, mode, row, fold, seed, split, op):
    df.insert(0, "method", method), df.insert(1, "mode", mode), df.insert(2, "row", row), df.insert(3, "fold", fold), df.insert(4, "seed", seed)
    df["split"], df["op"], df["reference_only"], df["nc_derived"] = split, op, reference_only(method, mode, row), nc_derived(row)
    return df


def records(method: str, mode: str | None = None, row: str | None = None, fold: str | None = None, seed: int | None = None, split: str = "test",
            op: str | None = None, trace: str | None = None, frames=None, columns=None, root: Path | None = None):
    """Per-frame records as a DataFrame, for one (method, mode, row, fold, seed). `method`: R, C, L, raa_rc, raa_rcl, ralf, grt, or
    baseline with mode = variant (fixed_cd, fixed_f, ...). `split`: test, val_assigned, val_clean; baselines: test, val. `op`: r1, fmax, swap,
    stored (test, every GT row, chamfer_m / f05 / p05 / r05 only); R, C, L: own; grt (R at F-max): fmax. On val_assigned, `row` filters to frames assigned that scenario. Traces default to the fold's on test."""
    pd = _pd()
    fold = normal_fold(fold)
    if method == "baseline":
        df = _frame((root or ROOT) / "records" / ("val" if split.startswith("val") else split) / fold / f"baseline__{mode}.npz", columns)
        df = df if frames is None else df[df["frame"].isin(frames)]
        return _attach(df, method, mode, row, fold, None, split, "own").reset_index(drop=True)
    mode = mode or method
    if method in SINGLE:
        op = "own"
    op = op or ("fmax" if method == "grt" else "r1")
    assert op in OPS, op
    traces = [trace] if trace else (dev_only(FOLDS[fold]) if split == "test" else val_traces(fold))
    out = []
    for t in traces:
        if op == "stored":
            from scoreboard.defs import old_metrics_name
            z = np.load(DATA / "results/chamfer" / old_metrics_name(method, mode, row, fold, seed) / t / "metrics.npz")
            d = {"chamfer_m": z["chamfer_m"].astype(np.float32), "p05": z["p05"].astype(np.float32), "r05": z["r05"].astype(np.float32), "f05": z["f05"].astype(np.float32)}
            d = {k: v for k, v in d.items() if columns is None or k in columns}
            f = pd.DataFrame({**d, "trace": t, "frame": np.arange(len(z["ts"])), "ts": z["ts"]})
        else:
            f = _frame(record_path(method, mode, row, fold, seed, t, split, op, root), columns)
            f["trace"] = t
        out.append(f)
    df = pd.concat(out, ignore_index=True)
    if split == "val_assigned" and row is not None:
        df = df[df["scen"] == row].reset_index(drop=True)
    if frames is not None:
        df = df[df["frame"].isin(frames)].reset_index(drop=True)
    return _attach(df, method, mode, row, fold, seed, split, op)


def val_traces(fold: str) -> list:
    from scoreboard.defs import assign_rows
    return sorted({t for t, _, _ in assign_rows(normal_fold(fold), "val")})


def selection(fold: str, root: Path | None = None) -> dict:
    return json.load(open((root or ROOT) / "baselines" / normal_fold(fold) / "selection.json"))


def skill(method: str, mode: str, row: str, fold: str, seed: int | None = None, op: str | None = None, baseline: str = "fixed", split: str = "test") -> dict:
    """SS_CD, SS_F, CIs (paired block bootstrap) against the validation-selected baseline. Another `baseline` than `fixed` is labelled exploratory."""
    from scoreboard.gate import skill_arrays
    fold = normal_fold(fold)
    m = records(method, mode, row, fold, seed, split=split, op=op, columns=["chamfer_m", "f05"])
    bc = records("baseline", f"{baseline}_cd", row, fold, split=split, columns=["chamfer_m"])
    bf = records("baseline", f"{baseline}_f", row, fold, split=split, columns=["f05"])
    out = skill_arrays(m, bc, bf)
    out["label"] = "selected on validation" if baseline == "fixed" else "exploratory: not the gate's baseline"
    out["reference_only"], out["nc_derived"] = reference_only(method, mode, row), nc_derived(row)
    return out


def logit_folder(method: str, mode: str | None, row: str, fold: str, seed: int | None, trace: str, split: str = "test") -> Path:
    fold = normal_fold(fold)
    dev_only([trace])
    t = trace.replace("/", "_")
    val = split.startswith("val")   # on validation a shard holds one view, so the key is the view and `row` is not used
    if method == "grt":
        return ROOT / "logits" / split / fold / "grt" / (split[4:] if val else radar_key(input_key(row, "R"))) / t
    return ROOT / "logits" / split / fold / f"s{seed}" / f"{method}_{mode}" / (split[4:] if val else input_key(row, mode)) / t


def logits(method: str, mode: str | None, row: str, fold: str, seed: int | None, trace: str, split: str = "test", decode: bool = True, frames=None):
    """Yields (GT row, timestamp, map [638 FOV columns, 256]): logits at the level mid-point, or uint8 levels with decode=False.
    "logit > t" for t on the 0.1 grid is exactly level >= scoreboard.defs.threshold_level(t), so threshold on levels. Level 0 means <= -9.9.
    On validation `row` is not used; each frame's scenario is in the shard's meta.json (`scen`, aligned with `rows`)."""
    r = LogitReader(logit_folder(method, mode, row, fold, seed, trace, split))
    try:
        for i, (rw, ts) in enumerate(zip(r.rows, r.ts)):
            if frames is not None and int(rw) not in frames:
                continue
            lv = r.frame(i)
            yield int(rw), float(ts), dequantise(lv) if decode else lv
    finally:
        r.close()


def residual(method: str, row: str, fold: str, seed: int, trace: str, mode: str = "CR", split: str = "test", frames=None):
    """Yields (GT row, CAPRA logit minus GRT logit on the same radar variant, mask of cells where neither side clips). Error <= 0.1 inside the mask."""
    a = LogitReader(logit_folder(method, mode, row, fold, seed, trace, split))
    b = LogitReader(logit_folder("grt", None, row, fold, None, trace, split))
    try:
        jb = {int(r): i for i, r in enumerate(b.rows)}
        for i, rw in enumerate(a.rows):
            if int(rw) not in jb or (frames is not None and int(rw) not in frames):
                continue
            la, lb = a.frame(i), b.frame(jb[int(rw)])
            yield int(rw), dequantise(la) - dequantise(lb), (la > 0) & (la < 255) & (lb > 0) & (lb < 255)
    finally:
        a.close(), b.close()


def manifest() -> list:
    """Current lines, one per path: a rewritten report keeps only its latest line. `nc_derived` (rule 11) is read from the path, the one thing every Hahner output has."""
    lines = []
    for f in sorted((ROOT / "manifest").glob("*.jsonl")):
        lines += [json.loads(ln) for ln in f.read_text().splitlines()]
    out = list({m["path"]: m for m in sorted(lines, key=lambda m: m["time"])}.values())
    for m in out:
        m["nc_derived"] = "hsmoke" in m["path"]
    return out


def verify(kind: str | None = None) -> list:
    """Checks every manifest line of a kind: file there, size and hash match. Returns the problems."""
    bad = []
    for m in manifest():
        if kind and m["kind"] != kind:
            continue
        p = ROOT / m["path"]
        if not p.exists():
            bad.append((m["path"], "missing"))
        elif p.is_file() and p.stat().st_size != m["bytes"]:
            bad.append((m["path"], f"size {p.stat().st_size} != {m['bytes']}"))
        elif p.is_file() and m.get("sha256") and hashlib.sha256(p.read_bytes()).hexdigest() != m["sha256"]:
            bad.append((m["path"], "hash"))
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["records", "skill", "shards", "verify"])
    ap.add_argument("--method"), ap.add_argument("--mode"), ap.add_argument("--row"), ap.add_argument("--fold")
    ap.add_argument("--seed", type=int), ap.add_argument("--split", default="test"), ap.add_argument("--op"), ap.add_argument("--trace")
    ap.add_argument("--frame", type=int, nargs="+"), ap.add_argument("--columns", nargs="+"), ap.add_argument("--head", type=int)
    ap.add_argument("--kind"), ap.add_argument("--baseline", default="fixed")
    a = ap.parse_args()
    if a.what == "records":
        df = records(a.method, a.mode, a.row, a.fold, a.seed, a.split, a.op, a.trace, a.frame, a.columns)
        print((df.head(a.head) if a.head else df).to_string())
    elif a.what == "skill":
        print(json.dumps(skill(a.method, a.mode, a.row, a.fold, a.seed, a.op, a.baseline, a.split), indent=1, default=float))
    elif a.what == "shards":
        for m in manifest():
            if a.kind is None or m["kind"] == a.kind:
                print(m["kind"], m["path"], m["frames"], m["bytes"])
    else:
        bad = verify(a.kind)
        print("\n".join(f"{p}: {w}" for p, w in bad) or "manifest verified")
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
