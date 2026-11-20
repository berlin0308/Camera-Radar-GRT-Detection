"""Bootstrap, gap closed and tables for the densified-CFAR probe (EXPLORATORY, CPU only; docs/explore/densified-cfar-prereg.md).

  python -m explore.densified_cfar.report          # -> OUT/report.json and OUT/report.md
"""
import json

import numpy as np

from explore.densified_cfar.common import DEGRADED, OUT, V4, VARIANTS
from scoreboard.metrics import COL
from scripts.protocol_v3_report import blocks, boot_means, ci, resample_weights

REC = OUT / "records"
GRT_DIR = V4 / "records/test/fifth/s0/rgrt_CR__cdmin"
MIN_GAP = 0.10


def load(name: str):
    f = REC / f"{name}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {"rec": z["rec"], "row": z["row"], "ts": z["ts"]}


def grt(radar: str, rows: np.ndarray):
    z = np.load(GRT_DIR / f"r-{radar}__outdoor_fifth.npz")
    assert np.array_equal(z["row"], rows), radar
    return {"rec": z["rec"], "row": z["row"], "ts": z["ts"]}


def stats(cf, dn, gr, W, bid, col="chamfer_m") -> dict:
    v = np.stack([cf["rec"][:, COL[col]], dn["rec"][:, COL[col]], gr["rec"][:, COL[col]]]).astype(np.float64)
    m = v.mean(1)
    B = boot_means(v, bid, W)                                         # [NB, 3]
    gap_b = (B[:, 0] - B[:, 1]) / (B[:, 0] - B[:, 2])
    return {"cfar": m[0], "dens": m[1], "grt": m[2],
            "cfar_minus_dens": m[0] - m[1], "cfar_minus_dens_ci": ci(B[:, 0] - B[:, 1]),
            "cfar_minus_grt": m[0] - m[2], "cfar_minus_grt_ci": ci(B[:, 0] - B[:, 2]),
            "dens_minus_grt": m[1] - m[2], "dens_minus_grt_ci": ci(B[:, 1] - B[:, 2]),
            "gap_closed": (m[0] - m[1]) / (m[0] - m[2]) if m[0] - m[2] else float("nan"), "gap_closed_ci": ci(gap_b),
            "cfar_ci": ci(B[:, 0]), "dens_ci": ci(B[:, 1]), "grt_ci": ci(B[:, 2])}


def reading(g: float) -> str:
    if g >= 0.5:
        return "needs densifier (>= 50 %): a fair CFAR baseline needs the densifier; restate the headline"
    if g <= 0.25:
        return "information gap real (<= 25 %)"
    return "in between (25 to 50 %): report both"


def main() -> None:
    out = {"clean": {}, "degraded": {}, "prior": None, "val": {}}
    gr = grt("clean", load("cfar_d1_all__fifth")["row"])
    bid, nb = blocks({"outdoor/fifth": gr["ts"]})
    W = resample_weights(nb, 0)
    out["blocks"] = int(nb)
    out["frames"] = int(len(gr["ts"]))
    out["grt"] = {"chamfer_m": float(gr["rec"][:, COL["chamfer_m"]].mean()), "f05": float(gr["rec"][:, COL["f05"]].mean())}
    for v in VARIANTS:
        cf, dn = load(f"cfar_{v}__fifth"), load(f"dens_{v}__fifth")
        thr_f = OUT / "runs" / v / "threshold.json"
        if thr_f.exists():
            out["val"][v] = {k: json.load(open(thr_f))[k] for k in ("cdmin", "val_cd_at_cdmin", "edge")}
        if cf is None:
            continue
        row = {"cfar_only": {"chamfer_m": float(cf["rec"][:, COL["chamfer_m"]].mean()), "f05": float(cf["rec"][:, COL["f05"]].mean())}}
        if dn is not None:
            assert np.array_equal(cf["row"], dn["row"])
            row["chamfer"] = stats(cf, dn, gr, W, bid)
            row["f05"] = stats(cf, dn, gr, W, bid, "f05")
            row["near_chamfer"] = stats(cf, dn, gr, W, bid, "b0_10_chamfer_m")
            row["far_chamfer"] = stats(cf, dn, gr, W, bid, "b10_22_chamfer_m")
            row["cells_pred"] = {"cfar": float(cf["rec"][:, COL["cells_pred"]].mean()), "dens": float(dn["rec"][:, COL["cells_pred"]].mean()),
                                 "grt": float(gr["rec"][:, COL["cells_pred"]].mean()), "gt": float(gr["rec"][:, COL["cells_gt"]].mean())}
        out["clean"][v] = row
    pr = load("prior__fifth")
    if pr is not None:
        v = pr["rec"][:, COL["chamfer_m"]].astype(np.float64)
        out["prior"] = {"chamfer_m": float(v.mean()), "ci": ci(boot_means(v[None], bid, W)[:, 0]), "f05": float(pr["rec"][:, COL["f05"]].mean())}
    trained = [v for v in out["val"] if v in out["clean"] and "chamfer" in out["clean"][v]]
    if trained:
        prim = min(trained, key=lambda v: out["val"][v]["val_cd_at_cdmin"])
        g = out["clean"][prim]["chamfer"]
        out["primary"] = {"variant": prim, "gap_closed": g["gap_closed"], "gap_closed_ci": g["gap_closed_ci"], "reading": reading(g["gap_closed"]),
                          "ci_straddles_bar": any(lo < b < hi for b in (0.25, 0.5) for lo, hi in [g["gap_closed_ci"]]), "selected_from": trained}
    for v in VARIANTS:
        for deg in DEGRADED:
            cf, dn = load(f"cfar_{v}__fifth__{deg}"), load(f"dens_{v}__fifth__{deg}")
            if cf is None or dn is None:
                continue
            gd = grt(deg, cf["row"])
            s = stats(cf, dn, gd, W, bid)
            s["gap_applies"] = s["cfar_minus_grt"] >= MIN_GAP
            out["degraded"].setdefault(v, {})[deg] = s
    json.dump(out, open(OUT / "report.json", "w"), indent=1, default=float)
    print(json.dumps(out.get("primary"), default=float))
    for v, r in out["clean"].items():
        if "chamfer" in r:
            c = r["chamfer"]
            print(f"{v}: CFAR {c['cfar']:.3f}  dens {c['dens']:.3f}  GRT {c['grt']:.3f}  gap {c['gap_closed']:.1%} [{c['gap_closed_ci'][0]:.1%}, {c['gap_closed_ci'][1]:.1%}]  "
                  f"dens-GRT {c['dens_minus_grt']:+.3f} [{c['dens_minus_grt_ci'][0]:+.3f}, {c['dens_minus_grt_ci'][1]:+.3f}]")
        else:
            print(f"{v}: CFAR only {r['cfar_only']['chamfer_m']:.3f}")
    if out["prior"]:
        print("prior", out["prior"])


if __name__ == "__main__":
    main()
