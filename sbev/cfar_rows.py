"""R (CFAR) maps on the Simple-BEV baseline's training and validation rows (variant B, docs/designs/simple-bev-baseline.md). Runs in envs/cfar.

The detector is bev/cfar_to_bev.py's, imported, not copied: make_detector (xwr CFAR-CASO defaults), read_iq with the radar degradation of
augment/radar_degrade (as --degrade), to_bev with az_sign -1, batches padded to one compiled shape. Only the row list differs from
cfar_to_bev's --every: these are the items' rows. Output, per (radar variant, trace):
  $SB/cache/cfar/<variant>/<trace>/occ.npy   packbits [n, 1024, 32]
  $SB/cache/cfar/<variant>/<trace>/rows.npy  GT rows, written last (= finished)
Test rows are not computed here: they are the v3.1 store's cache/rcfar.

  $CAPSTONE_ROOT/envs/cfar/bin/python -m sbev.cfar_rows --jobs 16       # after: python -m sbev.frames --fold fifth --cfar-todo
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BATCH = 8
AZ_SIGN = -1.0


def rows_todo() -> dict:
    """{(radar variant, trace): rows}, from the list `python -m sbev.frames --cfar-todo` wrote in the GRT env (no torch here)."""
    from sbev.common import sb_root
    z = np.load(sb_root() / "cache/cfar/todo.npz")
    return {tuple(k.split("|")): z[k] for k in sorted(z.files)}


def shard(variant: str, trace: str, rows: np.ndarray, out: Path, lo: int, hi: int) -> None:
    import jax.numpy as jnp
    from augment.radar_degrade import degradation_of
    from bev.cfar_to_bev import make_detector, radar_frames, read_iq, to_bev
    radar, idx, ts, res, dres = radar_frames(trace)
    degrade = degradation_of(None if variant == "clean" else variant)
    detect = make_detector(res, dres)
    occ = np.load(out / "occ.npy", mmap_mode="r+")
    for s0 in range(lo, hi, BATCH):
        rr = rows[s0:min(s0 + BATCH, hi)]
        iq = read_iq(radar, idx[rr], degrade, res, ts[rr])
        if len(rr) < BATCH:
            iq = np.concatenate([iq, np.zeros((BATCH - len(rr),) + iq.shape[1:], iq.dtype)])
        masks, xyzvs = map(np.asarray, detect(jnp.asarray(iq)))
        for b in range(len(rr)):
            occ[s0 + b] = np.packbits(to_bev(masks[b], xyzvs[b], res, AZ_SIGN), axis=-1)
    occ.flush()


def run(variant: str, trace: str, rows: np.ndarray, root: Path, jobs: int) -> None:
    out = root / variant / trace
    if (out / "rows.npy").exists():
        assert np.array_equal(np.load(out / "rows.npy"), rows), f"{out}: finished with other rows"
        return
    out.mkdir(parents=True, exist_ok=True)
    np.lib.format.open_memmap(out / "occ.npy", "w+", np.uint8, (len(rows), 1024, 32)).flush()
    np.save(out / "want.npy", rows)
    t0 = time.time()
    n = max(1, min(jobs, len(rows) // BATCH))
    threads = max(1, (os.cpu_count() or 2) // 2 // n)
    env = os.environ | {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={threads}",
                        "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
    bounds = np.linspace(0, len(rows), n + 1).astype(int)
    ws = [subprocess.Popen([sys.executable, "-m", "sbev.cfar_rows", "--worker", variant, trace, str(out), str(bounds[k]), str(bounds[k + 1])],
                           env=env, cwd=REPO, preexec_fn=lambda: os.nice(10)) for k in range(n)]
    if any(w.wait() for w in ws):
        raise RuntimeError(f"{variant} {trace}: a CFAR worker failed")
    (out / "want.npy").unlink()
    json.dump({"trace": trace, "variant": variant, "frames": int(len(rows)), "az_sign": AZ_SIGN, "detector": "bev.cfar_to_bev.make_detector (xwr CFARCASO defaults)",
               "batch": BATCH}, open(out / "meta.json", "w"), indent=1)
    tmp = out / f".rows.{os.getpid()}.npy"
    np.save(tmp, rows)
    os.replace(tmp, out / "rows.npy")
    print(f"cfar {variant} {trace}: {len(rows)} rows in {time.time() - t0:.0f}s with {n} workers", flush=True)


def main() -> None:
    sys.path.insert(0, str(REPO))
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        variant, trace, out, lo, hi = sys.argv[2:7]
        out = Path(out)
        shard(variant, trace, np.load(out / "want.npy"), out, int(lo), int(hi))
        return
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs=2, metavar=("VARIANT", "TRACE"), help="one group (checks)")
    ap.add_argument("--rows", type=int, nargs="+", help="with --only: these rows, written under --out")
    ap.add_argument("--out", help="output root (default $SB/cache/cfar)")
    a = ap.parse_args()
    from fusion.dev_split import refuse_final
    from sbev.common import sb_root
    root = Path(a.out) if a.out else sb_root() / "cache/cfar"
    work = {tuple(a.only): np.array(sorted(a.rows))} if a.only and a.rows else rows_todo()
    if a.only and not a.rows:
        work = {tuple(a.only): work[tuple(a.only)]}
    print(f"{sum(len(r) for r in work.values())} rows in {len(work)} (variant, trace) groups", flush=True)
    if a.list:
        for k, r in work.items():
            print(*k, len(r))
        return
    refuse_final([t for _, t in work])
    for (v, t), rows in work.items():
        run(v, t, rows, root, a.jobs)
    print("SBEV CFAR DONE", flush=True)


if __name__ == "__main__":
    main()
