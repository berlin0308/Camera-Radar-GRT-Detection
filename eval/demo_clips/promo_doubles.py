"""Doubled vehicle boxes in a promo stretch: how often one car carries two C+R-GRT vehicle detections (after NMS and the validation threshold, as drawn).

Batch B has no labels, so the cars come from the LiDAR GT export of each 5 Hz row: occupied GT cells in the camera FOV, <= 22.4 m, in Cartesian space
(0.2 m grid), dilated by one cell, connected components with an extent of at least 2.5 m (a car side or more; walls and poles are thinner or shorter
than that only in one direction, so every such cluster is listed with its extent for a visual check). A detection belongs to a cluster when its centre is
within 1.5 m of one of the cluster's cells. Doubled = a cluster holding two or more vehicle detections of the model in that row.
The LiDAR band misses most cars when the rig sits low (19-13-54), so the script also flags rows with two vehicle detections closer than one car length
and writes a thumbnail sheet of the promo's camera-with-detections tile at every 5 Hz row (flagged rows outlined red) for a visual count.
Output: one line per row and a summary; $CAPSTONE_ROOT/demo_clips/promo/final/doubles_<model>.json and doubles_<model>_rows.png.

  IQ1M_DATA=<promo root> python eval/demo_clips/promo_doubles.py --id F1 --model cr_tok
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_clips as D  # noqa: E402
import promo_prep as PP  # noqa: E402

CELL, MIN_EXT, NEAR = 0.2, 2.5, 1.5
CAR_LEN = 4.5                     # two vehicle detections closer than one car length: a candidate double (NMS already removed pairs < 2 m)


def clusters(occ: np.ndarray) -> list:
    """Packed GT row -> [(points [n, 2] x forward / y left, extent m)] of vehicle-sized clusters inside the FOV."""
    from scipy import ndimage
    g = np.unpackbits(occ, axis=-1, count=D.N_RNG).astype(bool)
    j, ir = np.nonzero(g)
    az = -90 + 180 * j / (D.N_AZ - 1)
    r = (ir + 0.5) * D.RES
    keep = (az >= D.FOV[0]) & (az <= D.FOV[1]) & (r < D.RMAX)
    x, y = r[keep] * np.cos(np.radians(az[keep])), -r[keep] * np.sin(np.radians(az[keep]))
    if not len(x):
        return []
    ix, iy = np.floor(x / CELL).astype(int), np.floor((y + D.RMAX) / CELL).astype(int)
    grid = np.zeros((ix.max() + 2, iy.max() + 2), bool)
    grid[ix, iy] = True
    lab, n = ndimage.label(ndimage.binary_dilation(grid), structure=np.ones((3, 3), bool))
    out = []
    for k in range(1, n + 1):
        m = lab[ix, iy] == k
        if m.sum() < 5:
            continue
        p = np.stack([x[m], y[m]], 1)
        ext = float(np.max(np.ptp(p, axis=0)))
        if ext >= MIN_EXT:
            out.append((p, ext))
    return out


def thumbs(s: dict, model: str, rows: list, flags: dict, out: Path) -> None:
    """Contact sheet of the camera-with-detections tile at every 5 Hz row (as the promo draws it), flagged rows outlined: the visual count."""
    import cv2
    import promo as P
    seg = P.Seg(s)
    tiles = []
    for r, t in rows:
        k = int(np.clip(np.ceil((t - s["t0"]) * D.FPS - 1e-6), 0, len(seg.T) - 1))   # the first output frame that holds this row
        while True:                                          # advance the sequential camera reader to frame k
            cam = seg.camera(k)
            break
        img = seg.cam_dets(seg.lifted(cam), model, float(seg.cts[seg.cam_idx[k]]), k)
        img = cv2.resize(img, (384, 216), interpolation=cv2.INTER_AREA)
        col = (255, 60, 60) if flags[r] else (90, 90, 90)
        cv2.rectangle(img, (0, 0), (383, 215), col, 3)
        n_v = sum(1 for b in seg.dets[model].by_row[r] if b["group"] == "vehicle")
        cv2.putText(img, f"t={t - s['t0']:.1f}  veh {n_v}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(img)
    while len(tiles) % 5:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", default="F1")
    ap.add_argument("--model", default="cr_tok")
    a = ap.parse_args()
    s = next(x for x in PP.promo_segments() if x["id"] == a.id)
    s["name"] = f"{s['id']}_{s['slug']}"
    gt = D.DATA / "cache/lidar_bev/clean" / s["trace"]
    occ, ts = np.load(gt / "occ.npy", mmap_mode="r"), np.load(gt / "ts.npy")
    dets = D.Dets(s["trace"], a.model, lidar_h=1.0)          # lidar_h only moves box z; centres are unaffected
    rows = [int(r) for r, t in zip(dets.rows, dets.rts) if s["t0"] <= t <= s["t1"]]
    per, n_car_rows, n_doubled_rows, n_veh_dets, n_unassigned, n_close, flags = [], 0, 0, 0, 0, 0, {}
    for r in rows:
        cl = clusters(np.asarray(occ[r]))
        vd = [b for b in dets.by_row[r] if b["group"] == "vehicle"]
        n_veh_dets += len(vd)
        counts = [0] * len(cl)
        for b in vd:
            dmin = [float(np.min(np.hypot(p[:, 0] - b["x"], p[:, 1] - b["y"]))) for p, _ in cl]
            if dmin and min(dmin) < NEAR:
                counts[int(np.argmin(dmin))] += 1
            else:
                n_unassigned += 1
        close = any(np.hypot(p["x"] - q["x"], p["y"] - q["y"]) < CAR_LEN for i_, p in enumerate(vd) for q in vd[i_ + 1:])
        flags[r] = close
        n_close += close
        dbl = [c for c in counts if c >= 2]
        n_car_rows += bool(cl)
        n_doubled_rows += bool(dbl)
        per.append({"row": r, "t": round(float(ts[r] - s["t0"]), 2), "clusters": [round(e, 1) for _, e in cl], "vehicle_dets": len(vd),
                    "dets_per_cluster": counts, "doubled": bool(dbl), "two_vehicle_dets_within_car_length": close})
        print(f"t={ts[r] - s['t0']:5.2f}  clusters {[round(e, 1) for _, e in cl]}  vehicle dets {len(vd)}  per cluster {counts}{'  DOUBLED' if dbl else ''}",
              flush=True)
    summary = {"segment": s["name"], "model": a.model, "rows": len(rows), "rows_with_a_vehicle_cluster": n_car_rows,
               "rows_with_a_doubled_cluster": n_doubled_rows, "vehicle_detections": n_veh_dets, "vehicle_detections_on_no_cluster": n_unassigned,
               "rows_with_two_vehicle_dets_within_4.5_m": n_close,
               "rule": f"cluster = connected occupied GT cells in the FOV with extent >= {MIN_EXT} m; detection on a cluster if within {NEAR} m"}
    print(json.dumps(summary, indent=1))
    out = D.OUT / "promo/final" / f"doubles_{a.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": per}, indent=1))
    thumbs(s, a.model, [(r, float(ts[r])) for r in rows], flags, out.with_name(f"doubles_{a.model}_rows.png"))
    print(f"wrote {out.with_name(f'doubles_{a.model}_rows.png')}")


if __name__ == "__main__":
    main()
