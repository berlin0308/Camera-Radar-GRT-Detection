"""EXPLORATORY D-lite scoring (design section 11), CPU: per-frame records (Chamfer, F@0.5 at C+R-CFAR's cd_min, continuous logit) of the three D-lite variants on every fifth test row.

For each of the 23 rows: the stored C+R-CFAR logits of the row's shard, GRT's stored map of the row's radar variant, the frozen gate probability; Delta from the trained head;
variants `gated` (z + g Delta), `ungated` (z + Delta) and `hard` (z + bit Delta, bit = the S-ii decision). Check: `base` (z alone) on the first 400 frames of clean and rain_s3 must equal the
stored C+R-CFAR records. Writes <out>/dlite_records/<row>.npz. nice it; pool of --procs processes with --threads torch threads each (default 4 x 2).

  python -m explore.gate.dlite_eval --out <dir>
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from explore.gate.dlite import FOLD, THR, Head, grt_logit  # noqa: E402
from iq1m_paths import DATA  # noqa: E402
from sbev.common import FAILURE_ROWS, ROWS21, sb_root_v4  # noqa: E402
from sbev.data import row_spec, shard_key  # noqa: E402
from scoreboard.defs import FOV_COLS, ROOT, dequantise, gt_frame, to_full  # noqa: E402
from scoreboard.metrics import COLUMNS, frame_record  # noqa: E402
from scoreboard.store import LogitReader  # noqa: E402

TRACE = "outdoor/fifth"
CD, F05 = COLUMNS.index("chamfer_m"), COLUMNS.index("f05")
ROWS = list(ROWS21) + list(FAILURE_ROWS)


def rec(logit: np.ndarray, t: str, row: int) -> tuple:
    r = frame_record(to_full(logit > THR), gt_frame(t, row))
    return r[CD], r[F05]


def task(args) -> str:
    out, name = args
    f = Path(out) / "dlite_records" / f"{name}.npz"
    if f.exists():
        return str(f)
    torch.set_num_threads(int(args_threads()))
    net = Head()
    net.load_state_dict(torch.load(Path(out) / "dlite_head.pt", map_location="cpu", weights_only=True))
    net.eval()
    gz = np.load(Path(out) / "dlite_gate.npz")
    g, bit = gz[name].astype(np.float32), gz[name + "|bit"].astype(np.float32)
    spec = row_spec(name)
    r = LogitReader(ROOT / "logits/test" / FOLD / "s0/sbev_cfar_CR" / shard_key(spec, "grt") / TRACE.replace("/", "_"))
    rows = np.asarray(r.rows)
    n = len(rows)
    assert len(g) == n
    if spec["keep_rad"] == 0:
        prob = None
    else:
        v = spec["radar"]
        prob = np.load((DATA / "cache/radar_bev/clean" if v == "clean" else sb_root_v4() / "cache/radar_bev" / v) / TRACE / "prob.npy", mmap_mode="r")
    variants = ["gated", "ungated", "hard", "base"]
    cd = {v: np.full(n, np.nan, np.float32) for v in variants}
    fs = {v: np.full(n, np.nan, np.float32) for v in variants}
    t0 = time.perf_counter()
    for i in range(0, n, 16):
        sl = slice(i, min(i + 16, n))
        zc = np.stack([dequantise(r.frame(j)) for j in range(sl.start, sl.stop)]).astype(np.float32)
        zg = grt_logit(np.stack([np.asarray(prob[int(x)]) for x in rows[sl]])) if prob is not None else grt_logit(np.zeros((sl.stop - sl.start, 1024, 256), np.uint8))
        with torch.no_grad():
            d = net.delta(torch.from_numpy(zc), torch.from_numpy(zg)).numpy()
        for k, j in enumerate(range(sl.start, sl.stop)):
            outs = {"gated": zc[k] + g[j] * d[k], "ungated": zc[k] + d[k], "hard": zc[k] + bit[j] * d[k]}
            if name in ("clean", "rain_s3") and j < 400:
                outs["base"] = zc[k]
            for v, lg in outs.items():
                cd[v][j], fs[v][j] = rec(lg, TRACE, int(rows[j]))
    r.close()
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f.with_suffix(".tmp.npz"), rows=rows, **{f"cd_{v}": cd[v] for v in variants}, **{f"f_{v}": fs[v] for v in variants})
    f.with_suffix(".tmp.npz").replace(f)
    print(f"{name}: {n} frames, {time.perf_counter() - t0:.0f} s", flush=True)
    return str(f)


_THREADS = 2


def args_threads() -> int:
    return _THREADS


def main() -> None:
    global _THREADS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rows", nargs="+", default=ROWS)
    a = ap.parse_args()
    _THREADS = a.threads
    ctx = mp.get_context("fork")
    with ctx.Pool(a.procs) as pool:
        pool.map(task, [(str(a.out), r) for r in a.rows], chunksize=1)
    print("D-LITE EVAL DONE", flush=True)


if __name__ == "__main__":
    main()
