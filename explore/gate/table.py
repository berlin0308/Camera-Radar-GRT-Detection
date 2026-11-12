"""The cue table: for each fold and scored row, the 11 per-frame cues (design 3.3) aligned with the stored per-frame records.

Reads only the cue caches written by explore.gate.cues_radar and explore.gate.cues_other and the clean `speed.npy`. `assemble` is the one place a cue vector is formed
(shared with the real-world check); it takes arrays of radar, ego and camera quantities and nothing else.

  python -m explore.gate.table           # writes <OUT>/cue_table.npz  (keys "<fold>/<row>" -> float32 [frames, 11]) and cue_table.json
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from explore.gate.paths import FOLD_TRACES, OUT, radar_variant, refuse_final  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

RADAR = ["nf_rise_db", "cube_ent", "cube_static", "cube_pmax_db", "speed", "n_det", "grt_mass", "grt_ent"]
CAM = ["cam_bright", "cam_contrast", "cam_sharp"]
CUES = RADAR + CAM
NF_FLOOR_DB = -30.0                  # a floor of 0 (all-zero I/Q) is clipped to this many dB below the trace's clean level; the same lower bound applies to cube_pmax_db
ZERO_CUBE = np.array([-12.0, -12.0, 0.0, 0.0])     # bev/radar_cube_stats.stats of an all-zero cube: log10(1e-12), log10(1e-12), entropy 0, zero-Doppler share 0


def trace_reference(floor_clean: np.ndarray, cube_clean: np.ndarray) -> dict:
    """The trace's clean level, a radar-only start-up calibration: median noise floor (dB) and median peak echo power (dB) over its clean test frames."""
    return {"nf_db": float(np.median(10 * np.log10(floor_clean))), "pmax_db": float(np.median(10 * cube_clean[:, 1]))}


def assemble(floor, cube, ref: dict, speed, n_det_log, grt, cam) -> np.ndarray:
    """[n, 11] cue matrix in CUES order. floor [n] linear thermal noise floor (0 = no radar signal); cube [n, 4] radar_cube_stats frame vector; speed [n] m/s;
    n_det_log [n] log(1 + detections); grt [n, 2] (log(1 + mass), entropy); cam [n, 3]."""
    floor = np.asarray(floor, np.float64)
    nf = np.where(floor > 0, 10 * np.log10(np.maximum(floor, 1e-30)) - ref["nf_db"], NF_FLOOR_DB)
    nf = np.maximum(nf, NF_FLOOR_DB)
    cube = np.asarray(cube, np.float64)
    cols = [nf, cube[:, 2], cube[:, 3], np.maximum(10 * cube[:, 1] - ref["pmax_db"], NF_FLOOR_DB), np.asarray(speed, np.float64), np.asarray(n_det_log, np.float64),
            np.asarray(grt, np.float64)[:, 0], np.asarray(grt, np.float64)[:, 1], *np.asarray(cam, np.float64).T]
    return np.stack(cols, axis=1).astype(np.float32)


def _npz(path: Path, *keys):
    z = np.load(path)
    return [z[k] for k in keys]


def row_cues(row_name: str, trace: str) -> tuple:
    """(rows, ts, X) of one scored row on one trace. Which input variant the row used comes from sbev.data.row_spec; sensor-absent rows get the all-zero input's cues."""
    from sbev.data import row_spec
    refuse_final(trace)
    spec = row_spec(row_name)
    t = trace.replace("/", "_")
    rows, ts, floor_c, cube_c = _npz(OUT / "radar/clean" / f"{t}.npz", "rows", "ts", "floor", "cube")
    ref = trace_reference(floor_c, cube_c)
    n = len(rows)
    if spec["keep_rad"] == 0:
        floor, cube = np.zeros(n), np.tile(ZERO_CUBE, (n, 1))
        n_det, grt = np.zeros(n), np.zeros((n, 2))
    else:
        rv = radar_variant(spec["radar"])
        r2, floor, cube = _npz(OUT / "radar" / rv / f"{t}.npz", "rows", "floor", "cube")
        assert np.array_equal(r2, rows)
        n_det = _npz(OUT / "other/cfar" / rv / f"{t}.npz", "v")[0][:, 0]
        grt = _npz(OUT / "other/grt" / rv / f"{t}.npz", "v")[0]
    if spec["keep_cam"] == 0:
        from explore.gate.cues_other import cam_cues_absent
        cam = np.tile(cam_cues_absent(), (n, 1))
    else:
        cam = _npz(OUT / "other/cam" / spec["camera"] / f"{t}.npz", "v")[0]
    speed = np.load(DATA / "cache/radar_bev/clean" / trace / "speed.npy")[rows]
    return rows, ts, assemble(floor, cube, ref, speed, n_det, grt, cam)


def fold_cues(fold: str, row_name: str) -> tuple:
    """(rows, ts_list, X) of a fold's row, the fold's test traces pooled in the records' order."""
    parts = [row_cues(row_name, t) for t in FOLD_TRACES[fold]]
    return np.concatenate([p[0] for p in parts]), [p[1] for p in parts], np.concatenate([p[2] for p in parts])


def main() -> None:
    from sbev.common import FAILURE_ROWS, ROWS21
    tab, meta = {}, {"cues": CUES, "rows": list(ROWS21) + list(FAILURE_ROWS), "n": {}}
    for fold in FOLD_TRACES:
        for r in meta["rows"]:
            rows, ts, X = fold_cues(fold, r)
            tab[f"{fold}/{r}"] = X
            tab[f"{fold}/{r}/rows"] = rows
            tab[f"{fold}/{r}/ts"] = np.concatenate(ts)
            meta["n"][f"{fold}/{r}"] = len(X)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "cue_table.npz", **tab)
    json.dump(meta, open(OUT / "cue_table.json", "w"), indent=1)
    print("cue table written:", len(meta["n"]), "fold-rows")


if __name__ == "__main__":
    main()
