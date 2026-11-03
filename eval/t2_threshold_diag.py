"""T2 threshold rules, diagnostic (10/16; pre-registered in docs/experiments.md the same day).

For each fold's trained adapter (results/fusion/t2s_<fold>/adapter.pt), every 4th GT row of the fold's test traces,
clean-radar rows (clean, night S1–S4, camera absent): mean Chamfer under
  R0   the shared threshold chosen on validation (threshold_val.json)
  R1   anchor: one threshold such that on the fold's validation rows the camera-absent adapter keeps as many FOV cells
       as GRT radar at its own operating point (prob uint8 >= 3)
  R2   per frame: keep the n highest adapter logits in the FOV, n = GRT radar's own FOV cell count in that frame
  R2g  R2 when the frame's radar Doppler-entropy flag is healthy, else R0
  grid best threshold on the test rows themselves (diagnostic only, never a result)
Writes results/sweep/t2_threshold_diag.md.

  python eval/t2_threshold_diag.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bev"))

import numpy as np  # noqa: E402
import optree  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from bev.grt_tokens_rows import load_grt, rows_loader  # noqa: E402
from eval.polar_chamfer import PolarChamfer2D  # noqa: E402
from eval.selector import h_cut  # noqa: E402
from fusion.token_adapter import FOVM, RES, TokenAdapter, load_unpatch  # noqa: E402
from fusion.token_adapter_scale import Items, Src, fold_items  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

FOLDS = {"fifth": "t2s_fifth", "ptbreeze": "t2s_ptbreeze", "shadyside.central": "t2s_central"}
CAMS = {"clean": "tc_clean", "night_s1": "tc_night_s1", "night_s2": "tc_night_s2", "night_s3": "tc_night_s3",
        "night_s4": "tc_night_s4", "cam_absent": None}
GRID = np.arange(-7.0, -1.99, 0.5)
R_U8 = 3
EVERY = 4
DEV = "cuda:0"


def radar_count(src_trace: str, rows) -> np.ndarray:
    p = np.load(DATA / "cache/radar_bev/clean" / src_trace / "prob.npy", mmap_mode="r")
    return np.array([int((np.asarray(p[r])[FOVM] >= R_U8).sum()) for r in rows])


def anchor_threshold(model, srcs, val) -> float:
    """R1: threshold whose camera-absent FOV cell count matches GRT radar's on the validation rows."""
    fov = torch.from_numpy(FOVM).to(DEV)[None, :, None]
    cnt = np.zeros(len(GRID))
    target = 0
    with torch.no_grad():
        for t in sorted({v[0] for v in val}):
            rows = [v[1] for v in val if v[0] == t]
            items = [(t, r, "clean") for r in rows]  # clean radar tokens; camera dropped below
            for q, c, _ in DataLoader(Items(srcs, items, 1.0), batch_size=16, num_workers=8):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(q.to(DEV).float(), c.to(DEV)).float()
                lg = lg.masked_fill(~fov, -1e9)
                cnt += np.array([(lg > th).sum().item() for th in GRID])
            target += radar_count(t, rows).sum()
    i = int(np.argmin(np.abs(cnt - target)))
    print(f"  anchor: radar cells {target}, adapter camera-absent cells per threshold {dict(zip(GRID.round(1), cnt.astype(int)))}", flush=True)
    return float(GRID[i])


def main() -> None:
    metric = PolarChamfer2D(mode="chamfer")
    fov = torch.from_numpy(FOVM).to(DEV)[None, :, None]
    out = ["# T2 threshold rules: diagnostic on clean-radar rows (every 4th GT row; pre-registered 10/16)\n",
           "Mean Chamfer (m). R0 = shared validation threshold; R1 = anchored to GRT radar's cell count on validation; "
           "R2 = per-frame radar cell count; R2g = R2 only where the radar entropy flag is healthy. "
           "'grid best' = the best single threshold on these test rows (diagnostic only, not a result).\n"]
    for fold, name in FOLDS.items():
        d = DATA / "results/fusion" / name
        model = TokenAdapter(load_unpatch(DEV)).to(DEV)
        model.load_state_dict(torch.load(d / "adapter.pt", map_location=DEV), strict=False)
        model.eval()
        t0 = json.load(open(d / "threshold_val.json"))["chosen"]
        train, val, test = fold_items(fold)
        srcs = {t: Src(t) for t in {v[0] for v in val} | set(test)}
        val = [v for v in val][:1500]
        t1 = anchor_threshold(model, srcs, val)
        hc = h_cut(test[0])
        print(f"{fold}: R0 {t0}, R1 {t1}, entropy cut {hc:.4f}", flush=True)
        cfg, grt, grabbed = load_grt("clean", DEV, 32, 8)
        res = {row: {"R0": [], "R1": [], "R2": [], "R2g": [], "grid": []} for row in CAMS}
        for t in test:
            s = srcs[t]
            rows = np.arange(0, len(s.gt), EVERY)
            ncell = radar_count(t, rows)
            healthy = np.load(DATA / "cache/radar_bev/clean" / t / "cube_frame.npy")[rows, 2] <= hc
            loader, _ = rows_loader(cfg, t, rows)
            i = 0
            with torch.no_grad():
                for batch in loader:
                    batch = optree.tree_map(lambda x: x.to(DEV), batch)
                    grt(grt.transform(batch))
                    q = grabbed["dec"].float()
                    b = q.shape[0]
                    rr = rows[i:i + b]
                    g = torch.from_numpy(np.stack([s.target(r) for r in rr])).to(DEV).bool() & fov
                    for row, cv in CAMS.items():
                        c = torch.from_numpy(np.stack([s.camera(cv, r) for r in rr])).to(DEV)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg = model(q, c).float().masked_fill(~fov, -1e9)
                        ch = lambda p: metric(p, g).cpu().numpy() * RES
                        res[row]["R0"].append(ch(lg > t0))
                        res[row]["R1"].append(ch(lg > t1))
                        flat = lg.flatten(1)
                        p2 = torch.zeros_like(flat, dtype=torch.bool)
                        for k in range(b):
                            n = int(ncell[i + k])
                            if n > 0:
                                p2[k, torch.topk(flat[k], n).indices] = True
                        p2 = p2.view_as(lg)
                        r2 = ch(p2)
                        res[row]["R2"].append(r2)
                        res[row]["R2g"].append(np.where(healthy[i:i + b], r2, res[row]["R0"][-1]))
                        if row in ("clean", "night_s3", "cam_absent"):
                            res[row]["grid"].append(np.stack([ch(lg > th) for th in GRID], 1))
                    i += b
        del grt
        torch.cuda.empty_cache()
        out += [f"## {fold} (R0 {t0}, R1 {t1})\n", "| row | R0 | R1 | R2 | R2g | grid best (diag) |", "|---|---|---|---|---|---|"]
        for row in CAMS:
            m = {k: float(np.concatenate(v).mean()) for k, v in res[row].items() if k != "grid"}
            gb = ""
            if res[row]["grid"]:
                gm = np.concatenate(res[row]["grid"]).mean(0)
                gb = f"{gm.min():.3f} at {GRID[int(np.argmin(gm))]:.1f}"
            out.append(f"| {row} | {m['R0']:.3f} | {m['R1']:.3f} | {m['R2']:.3f} | {m['R2g']:.3f} | {gb} |")
            print(fold, row, {k: round(v, 3) for k, v in m.items()}, gb, flush=True)
        out.append("")
        (DATA / "results/sweep/t2_threshold_diag.md").write_text("\n".join(out) + "\n")
    print("DIAG DONE", flush=True)


if __name__ == "__main__":
    main()
