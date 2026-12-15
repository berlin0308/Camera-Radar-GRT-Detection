"""Degraded CFAR meta for the robust C+R pair (docs/designs/v5-robust-train.md section 0a): every fold-fifth training frame's assigned seen condition
(sbev.v5r.build_rows, the section 0 assignment, unchanged), 5 sweeps, under configs/degradation_v5.yaml -> $V5_ROOT/v5r/cache/cfar_meta/<cond>/<trace>.

The detections come from bev/cfar_to_bev.py --meta (the cfar env; the command v5 used for its rebuilt test rows, scripts/run_v5_phase0.sh cfar), run by
scripts/run_v5r_cr.sh on the rows files this module writes. Each folder is stamped with sbev.common_v5.stamp. This module imports no torch at the top.

  plan      rows files $V5_ROOT/v5r/cr/rows/<cond>/<trace>.npy and plan.json; refuses rows that differ from the section 0 store's plan_rows.npz
  jobs      print "<cond> <trace> <rows file> <out root>" for every group not finished yet (the driver loops over them)
  check     compare a scratch rebuild of v5's rebuilt test rows (--scratch, one trace / condition / --limit rows) with v5's cache: equal detections per frame
  verify    every planned group is finished with the planned rows and stamped -> $V5_ROOT/v5r/cr/cfar_build.ok
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

SWEEPS = 5


def cr_root() -> Path:
    from sbev.common_v5 import writable
    from sbev.v5r import v5r_root
    return writable(v5r_root() / "cr")


def cache_root() -> Path:
    from sbev.common_v5 import writable
    from sbev.v5r import v5r_root
    return writable(v5r_root() / "cache" / "cfar_meta")


def plan_rows() -> dict:
    """{cond: {trace: rows}} of section 0 (sbev.v5r.build_rows, seed 0)."""
    from sbev.v5r import build_rows
    return build_rows(0)


def store_plan() -> dict:
    """The section 0 store's plan_rows.npz as {cond: {trace: rows}}."""
    from sbev.v5r import v5r_root
    z = np.load(v5r_root() / "plan_rows.npz")
    out = {}
    for k in z.files:
        kind, rest = k.split("|", 1)
        if kind == "cond":
            c, t = rest.split("|")
            out.setdefault(c, {})[t] = z[k]
    return out


def same_plan(a: dict, b: dict) -> bool:
    return sorted(a) == sorted(b) and all(sorted(a[c]) == sorted(b[c]) and all(np.array_equal(a[c][t], b[c][t]) for t in a[c]) for c in a)


def rows_file(c: str, t: str) -> Path:
    return cr_root() / "rows" / c / f"{t}.npy"


def finished(d: Path, rows: np.ndarray) -> bool:
    return (d / "rows.npy").exists() and np.array_equal(np.load(d / "rows.npy"), rows)


def stamped(d: Path) -> bool:
    from sbev.common_v5 import DEGRADATION_V5, config_sha256
    s = d / "v5_degradation.json"
    return s.exists() and json.loads(s.read_text())["sha256"] == config_sha256(DEGRADATION_V5)


def cmd_plan(a) -> None:
    from fusion.dev_split import refuse_final
    rows = plan_rows()
    if not same_plan(rows, store_plan()):
        raise SystemExit("sbev.v5r.build_rows(0) differs from $V5_ROOT/v5r/plan_rows.npz: the section 0 assignment is not reproduced")
    refuse_final(sorted({t for d in rows.values() for t in d}))
    h = hashlib.sha256()
    for c in sorted(rows):
        for t in sorted(rows[c]):
            f = rows_file(c, t)
            f.parent.mkdir(parents=True, exist_ok=True)
            if not f.exists() or not np.array_equal(np.load(f), rows[c][t]):
                np.save(f, rows[c][t])
            h.update(f"{c}|{t}".encode() + rows[c][t].tobytes())
    plan = {"what": "degraded CFAR meta, 5 sweeps, for the robust C+R pair (docs/designs/v5-robust-train.md section 0a)", "seed": 0, "sweeps": SWEEPS,
            "rows_per_condition": {c: int(sum(len(r) for r in d.values())) for c, d in rows.items()},
            "traces": sorted({t for d in rows.values() for t in d}), "rows_sha256": h.hexdigest()}
    (cr_root() / "plan.json").write_text(json.dumps(plan, indent=1))
    print(json.dumps(plan))


def cmd_jobs(a) -> None:
    rows = plan_rows()
    for c in sorted(rows):
        for t in sorted(rows[c]):
            d = cache_root() / c / t
            if not (finished(d, rows[c][t]) and stamped(d)):
                print(c, t, rows_file(c, t), cache_root() / c)


def cmd_verify(a) -> None:
    rows = plan_rows()
    bad, n, frames = [], 0, 0
    for c in sorted(rows):
        for t in sorted(rows[c]):
            d = cache_root() / c / t
            if not finished(d, rows[c][t]):
                bad.append(f"{c}/{t}: not finished with the planned rows")
                continue
            if not stamped(d):
                bad.append(f"{c}/{t}: no v5 stamp")
            m = json.loads((d / "meta.json").read_text())
            if m["sweeps"] != SWEEPS or m["degrade"] != c:
                bad.append(f"{c}/{t}: meta.json says sweeps {m['sweeps']}, degrade {m['degrade']}")
            n += 1
            frames += int(m["frames"])
    print("\n".join(bad[:50]) or f"VERIFY OK: {n} groups, {frames} radar frames")
    if bad:
        raise SystemExit(f"{len(bad)} problems")
    (cr_root() / "cfar_build.ok").write_text(json.dumps({"groups": n, "radar_frames": frames}))


def compare_meta(scratch: Path, ref: Path) -> tuple:
    """(frames compared, frames differing): every radar frame of the scratch store against the same frame of the reference store."""
    from bev.cfar_sweeps import MetaStore
    s, r = MetaStore(scratch), MetaStore(ref)
    diff = sum(not np.array_equal(s.frame(f), r.frame(f)) for f in s.frames)
    return len(s.frames), int(diff)


def cmd_check(a) -> None:
    """The scratch rebuild was made by the driver (cfar_to_bev.py --meta on --rows-out); compare it with v5's cache of the same rows."""
    from sbev.common_v5 import sb_root_v5
    if a.rows_out:
        rows = np.load(sb_root_v5().parent / "scoreboard_v4/cache/rows/test" / f"{a.trace}.npy")[:a.limit]
        Path(a.rows_out).parent.mkdir(parents=True, exist_ok=True)
        np.save(a.rows_out, rows)
        print(f"wrote {len(rows)} rows to {a.rows_out}")
        return
    n, diff = compare_meta(Path(a.scratch) / a.trace, sb_root_v5() / "cache/cfar_meta" / a.cond / a.trace)
    print(f"CHECK {a.cond} {a.trace}: {n} radar frames compared, {diff} differing")
    if diff or not n:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["plan", "jobs", "check", "verify"])
    ap.add_argument("--trace", default="outdoor/shadyside.central")
    ap.add_argument("--cond", default="rain_s1")
    ap.add_argument("--limit", type=int, default=64)
    ap.add_argument("--scratch", help="check: the scratch output root (<root>/<trace>)")
    ap.add_argument("--rows-out", help="check: write the first --limit test rows of --trace here and stop")
    a = ap.parse_args()
    {"plan": cmd_plan, "jobs": cmd_jobs, "check": cmd_check, "verify": cmd_verify}[a.what](a)


if __name__ == "__main__":
    main()
