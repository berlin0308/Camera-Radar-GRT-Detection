"""EXPLORATORY: C+R-GRT robust finetune on fold fifth (docs/explore/cr-grt-robust-ft-prereg.md). Not a registered column; no claim.

Starts from the clean-trained C+R-GRT ($V5_ROOT/runs/cr_grt_fifth_s0/final.pt) and trains 5,000 steps on the v5r option C mixture (sbev/v5r.py's
assign / schedule, imported, unchanged; camera and radar degraded together, modality dropout over camera / radar), then forwards and scores.
Every v5 file is used as is (sbev/train_v5.py's step_loss, sbev/forward_v5.py's run_pass, eval/v5_score.py's Fold); nothing is edited.
Outputs go to $IQ1M_DATA/explore/cr-grt-robust-ft/ only: run/ (weights, log), det/cr_grt_rft/<row>/<trace>/det.npz, results/. The formal
det, logits, runs and caches are only read.

  python -m explore.robust_ft.cr_grt_ft train --device cuda:0                    # resumes from run/last.pt; exit 7/8: budget stops (see below)
  python -m explore.robust_ft.cr_grt_ft forward --split val --device cuda:0
  python -m explore.robust_ft.cr_grt_ft forward --split test --device cuda:0
  python -m explore.robust_ft.cr_grt_ft score                                    # CPU
Budget (the prereg): exit 7 if the rate after 250 steps projects booked + this run + 0.7 h of forwards above CAP_H (3.5); exit 8 (last.pt saved)
if booked + elapsed + 0.7 passes HARD_H (4.0). "booked" is what the cr-grt-robust-ft stages hold on the explore line when this process starts
(booked_h(); --booked-h overrides it).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

COLUMN, BASE, FOLD, SEED = "cr_grt_rft", "cr_grt", "fifth", 0
STEPS, LR_FT, DRAW_SEED = 5000, 1e-4, (0, 201)
CKPT_EVERY_FT = 500
CAP_H, HARD_H, FWD_H = 3.5, 4.0, 0.7
RATE_CHECK_STEP = 250
RATE_WINDOW_FROM = 150  # amendment 1 (2026-11-22): the rate is measured over steps 150-250 of a process, not from its start
STAGE_PREFIX = "cr-grt-robust-ft"
MODS = ("camera", "radar")
COMPARE = ("c", "cr_grt", "cr_cfar", COLUMN)
FT_FILES = ["explore/robust_ft/cr_grt_ft.py"]


def exp_root() -> Path:
    from iq1m_paths import DATA
    return DATA / "explore" / "cr-grt-robust-ft"


def booked_h() -> float:
    """GPU-h the cr-grt-robust-ft stages hold on the explore ledger line."""
    from sbev.budget import ledger_rows
    from sbev.common import sb_root_v4
    return sum(r["gpu_s"] for r in ledger_rows(sb_root_v4() / "ledger", "explore") if r["stage"].startswith(STAGE_PREFIX + " ")) / 3600


def code_hashes() -> dict:
    """The weight-code hashes v5 records (sbev.common_v5.weight_hashes_v5) plus this file and sbev/v5r.py (assign / schedule)."""
    from sbev.common_v5 import weight_hashes_v5
    return {**weight_hashes_v5(), **{f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in FT_FILES + ["sbev/v5r.py"]}}


def draws(n_items: int) -> tuple:
    """(order int64 [STEPS x 40], clean bool, drop int8 (-1 none, 0 camera, 1 radar), assigned condition index int8 [n_items])."""
    from sbev.train import ACCUM, MICRO
    from sbev.v5r import assign, schedule
    n = STEPS * MICRO * ACCUM
    order = np.random.default_rng(DRAW_SEED).integers(0, n_items, n)
    clean, drop = schedule(n, len(MODS), SEED)
    return order, clean, drop, assign(n_items, SEED)


def draw_inputs(cond: str | None, drop: int) -> dict:
    """camera / radar variant and keep flags of one draw: cond None = clean; drop -1 none, 0 camera, 1 radar."""
    v = "clean" if cond is None else cond
    return {"camera": v, "radar": v, "keep_cam": 0.0 if drop == 0 else 1.0, "keep_rad": 0.0 if drop == 1 else 1.0}


def ft_dataset():
    import torch
    from torch.utils.data import Dataset
    from sbev.data_v5 import SourcesV5, Targets
    from sbev.v5r import SEEN, v5r_root

    class SourcesFt(SourcesV5):
        """SourcesV5 (radar grt) plus the v5r store for the seen conditions (as sbev.v5r.SourcesV5r: frames/<cond>, radar_bev/<cond> stamped)."""

        def __init__(self) -> None:
            super().__init__("grt")
            self._ft = {}

        def _store(self, sub: str, v: str, t: str, name: str):
            from fusion.dev_split import refuse_final
            from sbev.data import RowStore
            if (sub, v, t) not in self._ft:
                d = v5r_root() / "cache" / sub / v / refuse_final([t])[0]
                if sub == "radar_bev":
                    from sbev.common_v5 import DEGRADATION_V5, config_sha256
                    s = d / "v5_degradation.json"
                    if not s.exists() or json.loads(s.read_text())["sha256"] != config_sha256(DEGRADATION_V5):
                        raise SystemExit(f"{d}: not stamped with configs/degradation_v5.yaml's sha256")
                self._ft[(sub, v, t)] = RowStore(d, name)
            return self._ft[(sub, v, t)]

        def image(self, t, row, cam):
            return self._store("frames", cam, t, "rgb")[row] if cam in SEEN else super().image(t, row, cam)

        def prob(self, t, row, v):
            return np.array(self._store("radar_bev", v, t, "prob")[row]) if v in SEEN else super().prob(t, row, v)

    class FtSet(Dataset):
        def __init__(self, items, order, clean, drop, assigned, offset: int = 0) -> None:
            self.items, self.order, self.clean, self.drop, self.assigned, self.offset = items, order, clean, drop, assigned, offset
            self.src = self.tg = None

        def __len__(self) -> int:
            return len(self.order) - self.offset

        def spec(self, j: int) -> tuple:
            g = self.offset + j
            i = int(self.order[g])
            return i, draw_inputs(None if self.clean[g] else SEEN[int(self.assigned[i])], int(self.drop[g]))

        def __getitem__(self, j: int):
            if self.src is None:
                self.src, self.tg = SourcesFt(), Targets()
            i, s = self.spec(j)
            t, row, _ = self.items[i]
            img = torch.from_numpy(self.src.image(t, row, s["camera"])).permute(2, 0, 1)
            out = (img, torch.from_numpy(self.src.prob(t, row, s["radar"])), torch.from_numpy(self.src.gt(t, row)), s["keep_cam"], s["keep_rad"])
            m, c, o, h = self.tg.of(t, row)
            return out + (torch.from_numpy(m), torch.from_numpy(c), torch.from_numpy(o), h)

    return FtSet


def train(a) -> None:
    import torch
    from torch.utils.data import DataLoader
    from fusion.dev_split import refuse_final
    from sbev.common_v5 import config_sha256, sb_root_v5
    from sbev.data import clean_items, items_of
    from sbev.model_v5 import SimpleBEVDet
    from sbev.train import ACCUM, CLIP, EPS, MICRO, WD, atomic_save
    from sbev.train_v5 import REGISTERED_CONFIG_SHA256, step_loss
    if config_sha256() != REGISTERED_CONFIG_SHA256:
        raise SystemExit("configs/v5_detection.yaml is not the registered one")
    if a.booked_h is None:
        a.booked_h = booked_h()
    run = exp_root() / "run"
    run.mkdir(parents=True, exist_ok=True)
    if (run / "trained.ok").exists():
        print("trained before", flush=True)
        return
    base = sb_root_v5() / "runs" / f"{BASE}_{FOLD}_s{SEED}"
    bcfg = json.loads((base / "run_config.json").read_text())
    train_items, _, test = items_of(FOLD)
    refuse_final(test)
    items = clean_items(train_items)
    assert len(items) == bcfg["train_frames"], (len(items), bcfg["train_frames"])
    order, clean, drop, assigned = draws(len(items))
    code = code_hashes()
    dev = a.device
    model = SimpleBEVDet("grt").to(dev)
    model.load_state_dict(torch.load(base / "final.pt", map_location=dev, weights_only=True))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR_FT, weight_decay=WD, eps=EPS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR_FT, STEPS + 100, pct_start=0.05, cycle_momentum=False, anneal_strategy="linear")
    cfg = {"column": COLUMN, "exploratory": True, "prereg": "docs/explore/cr-grt-robust-ft-prereg.md", "start": str(base / "final.pt"),
           "start_sha256": hashlib.sha256((base / "final.pt").read_bytes()).hexdigest(), "fold": FOLD, "seed": SEED, "steps": STEPS, "lr": LR_FT,
           "schedule": "OneCycle linear, 5 % warm-up", "micro": MICRO, "accum": ACCUM, "clip": CLIP, "weight_decay": WD, "train_frames": len(items),
           "draw_seed": list(DRAW_SEED), "draws_clean": float(clean.mean()), "draws_drop": {m: float((drop == k).mean()) for k, m in enumerate(MODS)},
           "assigned": {c: int((assigned == k).sum()) for k, c in enumerate(("rain_s1", "rain_s2", "snow_s1", "snow_s2"))},
           "gpu": torch.cuda.get_device_name(dev), "code": code}
    if (run / "run_config.json").exists():
        old = json.loads((run / "run_config.json").read_text())
        if old["code"] != code:
            raise SystemExit("code changed since this finetune started")
    else:
        (run / "run_config.json").write_text(json.dumps(cfg, indent=1))
    step = 0
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step = int(ck["step"])
        print(f"resumed at step {step}", flush=True)
    FtSet = ft_dataset()
    start_micro = step * ACCUM
    loader = DataLoader(FtSet(items, order, clean, drop, assigned, offset=start_micro * MICRO), batch_size=MICRO, shuffle=False, drop_last=True,
                        num_workers=a.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    log = open(run / "log.jsonl", "a")
    save = lambda: atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, run / "last.pt")  # noqa: E731
    print(f"{COLUMN}: from {base.name}/final.pt, {len(items)} frames, step {step}/{STEPS}, lr {LR_FT}, booked before {a.booked_h:.2f} GPU-h", flush=True)
    t0, s0, acc, cnt = time.perf_counter(), step, {}, {}
    t_win = None  # wall time at step s0 + RATE_WINDOW_FROM: the rate check measures steps s0+150..s0+250, after the loader warm-up (amendment 1)
    for k, batch in enumerate(loader):
        mi = start_micro + k
        loss, comp = step_loss(model, batch, dev, np.random.default_rng((SEED, mi)))
        (loss / ACCUM).backward()
        for name, v in {"loss": loss.detach(), **comp}.items():
            acc[name], cnt[name] = acc.get(name, 0.0) + v, cnt.get(name, 0) + 1
        if (mi + 1) % ACCUM:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        el = (time.perf_counter() - t0) / 3600
        rate = (step - s0) / max(el * 3600, 1e-9)
        if step % 50 == 0:
            row = {"step": step, **{n: float(v) / cnt[n] for n, v in acc.items()}, "lr": sched.get_last_lr()[0], "steps_per_s": rate}
            print(f"step {step}/{STEPS} loss {row['loss']:.4f} lr {row['lr']:.2e} ({rate:.3f} steps/s, {(STEPS - step) / rate / 3600:.2f} h left; "
                  f"GPU-h {a.booked_h + el:.2f})", flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        acc, cnt = {}, {}
        if step - s0 == RATE_WINDOW_FROM:
            t_win = time.perf_counter()
        if step - s0 == RATE_CHECK_STEP:
            rate_w = (RATE_CHECK_STEP - RATE_WINDOW_FROM) / max(time.perf_counter() - t_win, 1e-9)
            proj = a.booked_h + el + (STEPS - step) / rate_w / 3600 + FWD_H
            print(f"rate check at step {step}: {rate_w:.3f} steps/s over steps {s0 + RATE_WINDOW_FROM}-{step} ({rate:.3f} since start), "
                  f"projected {proj:.2f} GPU-h (cap {CAP_H})", flush=True)
            if proj > CAP_H:
                save()
                print(f"BUDGET STOP: projection {proj:.2f} passes {CAP_H} GPU-h", flush=True)
                sys.exit(7)
        if a.booked_h + el + FWD_H > HARD_H:
            save()
            print(f"BUDGET STOP: {a.booked_h + el:.2f} + {FWD_H} passes {HARD_H} GPU-h", flush=True)
            sys.exit(8)
        if step % CKPT_EVERY_FT == 0 and step < STEPS:
            save()
        if step >= STEPS:
            break
    assert step == STEPS, f"loader ended at step {step} of {STEPS}"
    atomic_save(model.state_dict(), run / "final.pt")
    (run / "trained.ok").write_text(json.dumps({"steps": step, "gpu_h_wall_this_process": (time.perf_counter() - t0) / 3600}))
    (run / "last.pt").unlink(missing_ok=True)
    print("DONE", COLUMN, flush=True)


def det_path_ft(column: str, seed: int, row: str, trace: str) -> Path:
    return exp_root() / "det" / column / row / trace / "det.npz"


def route_det_paths() -> None:
    """sbev.forward_v5.det_path for this column -> the explore det root; every other column keeps the formal path (read only)."""
    import sbev.forward_v5 as FV
    if getattr(FV.det_path, "_ft", False):
        return
    formal = FV.det_path

    def det_path(column, seed, row, trace):
        return det_path_ft(column, seed, row, trace) if column == COLUMN else formal(column, seed, row, trace)
    det_path._ft = True
    FV.det_path = det_path


def forward(a) -> None:
    import torch
    from detect.gt_candidates import label_rows_with_teacher
    from sbev.data import CLEAN, shard_key, test_rows
    from sbev.data_v5 import RowSetV5
    from sbev.det_decode import save_det
    from sbev.forward_v5 import run_pass, test_rows_of_v5
    from sbev.gate_v5 import FOLD_TRACES, forward_rows
    from iq1m_paths import DATA
    run = exp_root() / "run"
    if not (run / "trained.ok").exists():
        raise SystemExit(f"{run} is not trained")
    if json.loads((run / "run_config.json").read_text())["code"] != code_hashes():
        raise SystemExit("code differs from what trained this finetune")
    dev = a.device
    model = SimpleBEVDet_grt(dev)
    model.load_state_dict(torch.load(run / "final.pt", map_location=dev, weights_only=True))
    model.eval()
    t0, n = time.time(), 0
    if a.split == "val":
        for t, rows in sorted(forward_rows(FOLD).items()):
            p = det_path_ft(COLUMN, SEED, "val_clean", t)
            if p.exists():
                continue
            rows = np.array(sorted(int(r) for r in rows))
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
            dets = run_pass(model, RowSetV5([(t, int(r), CLEAN) for r in rows], "grt", targets=False), dev, None)
            save_det(p, rows, ts, dets)
            n += len(rows)
            print(f"val {t}: {len(rows)} frames", flush=True)
    else:
        for t in FOLD_TRACES[FOLD]:
            lab = set(int(r) for r in label_rows_with_teacher(t)[0])
            rows = np.array([int(r) for r in test_rows(t) if int(r) in lab])
            assert len(rows) == len(lab), f"{t}: {len(lab) - len(rows)} label rows are not test rows"
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rows]
            by_key = {}
            for name, spec in test_rows_of_v5(BASE):
                by_key.setdefault(shard_key(spec, "grt"), (spec, []))[1].append(name)
            for key, (spec, names) in by_key.items():
                paths = [det_path_ft(COLUMN, SEED, nm, t) for nm in names]
                if all(p.exists() for p in paths):
                    continue
                dets = run_pass(model, RowSetV5([(t, int(r), spec) for r in rows], "grt", targets=False), dev, None)
                for p in paths:
                    save_det(p, rows, ts, dets)
                n += len(rows)
                print(f"test {t} {key} ({', '.join(names)}): {len(rows)} frames ({time.time() - t0:.0f}s)", flush=True)
    print(f"FORWARD {COLUMN} {a.split} DONE: {n} frames in {time.time() - t0:.0f}s", flush=True)


def SimpleBEVDet_grt(dev):
    from sbev.model_v5 import SimpleBEVDet
    return SimpleBEVDet("grt").to(dev)


GROUPS = (("seen", ("rain_s1", "rain_s2", "snow_s1", "snow_s2")), ("held-out severity", ("rain_s3", "rain_s4", "snow_s3", "snow_s4")),
          ("smoke", ("smoke_s1", "smoke_s2", "smoke_s3", "smoke_s4")), ("mud", ("mud_s1", "mud_s2", "mud_s3", "mud_s4")),
          ("reference", ("clean", "night_s1", "night_s2", "night_s3", "night_s4")))


def score_rows() -> list:
    """[(group, row)]: each degraded row with its radar-clean twin, then clean / night, then the absent rows."""
    out = []
    for g, rows in GROUPS:
        for r in rows:
            out.append((g, r))
            if g != "reference":
                out.append((g, r + "_rc"))
    return out + [("absent", "camera_absent"), ("absent", "radar_absent")]


def read_row(gain: dict | None, ap_ft: float, ap_cfar: float) -> str:
    """The prereg's reading of one row: gain = {diff, ci} of finetuned minus clean-trained C+R-GRT (S0)."""
    if gain is None:
        return "-"
    lo, hi = gain["ci"]
    if lo <= 0:
        return "not recovered"
    return "recovered" if ap_ft >= ap_cfar - 0.05 else "partial"


def verdict(readings: list) -> str:
    if all(x == "recovered" for x in readings):
        return "recovered"
    if all(x == "not recovered" for x in readings):
        return "not recovered"
    return "partial"


def score(a) -> dict:
    import v5_interim_contrast as IC
    from eval import v5_score as V
    route_det_paths()
    c = V.constants()
    recs, labels = V.label_set(a.version)
    F = V.Fold(FOLD, recs, a.version)
    for col in COMPARE:
        if not F.has(col, SEED, "clean"):
            raise SystemExit(f"{col} has no detections")
    sc = V.SCORINGS[0]
    ser = lambda col, row: {sc: F.series(col, SEED, row, sc)}      # noqa: E731
    out = {"label": "EXPLORATORY C+R-GRT robust finetune, fifth s0 (docs/explore/cr-grt-robust-ft-prereg.md)", "scoring": sc, "group": "vru",
           "bucket": "near", "provenance": V.provenance(labels, c), "nms": {col: F.nms(col, SEED) for col in COMPARE}, "rows": {}}
    for g, row in score_rows():
        rec = {"group": g, "ap": {}}
        for col in COMPARE:
            r = IC.c_row(row) if col == "c" else row
            if r is not None:
                rec["ap"][col] = F.series(col, SEED, r, sc).value()
        A = ser(COLUMN, row)
        rec["ft-cr_grt"] = IC.diff(A, ser("cr_grt", row), F.W)[sc]
        rec["ft-cr_cfar"] = IC.diff(A, ser("cr_cfar", row), F.W)[sc]
        rec["reading"] = read_row(rec["ft-cr_grt"], rec["ap"][COLUMN], rec["ap"]["cr_cfar"])
        out["rows"][row] = rec
        print(row, {k: round(v, 3) for k, v in rec["ap"].items()}, round(rec["ft-cr_grt"]["diff"], 3), rec["reading"], flush=True)
    rr = out["rows"]
    out["verdict"] = verdict([rr["rain_s3"]["reading"], rr["rain_s4"]["reading"]])
    out["beside"] = {"snow_s3_s4": verdict([rr["snow_s3"]["reading"], rr["snow_s4"]["reading"]]), "mud_s3": rr["mud_s3"]["reading"],
                     "worse_on_reference": [r for r in ("clean", "night_s1", "night_s2", "night_s3", "night_s4") if rr[r]["ft-cr_grt"]["ci"][1] < 0]}
    res = exp_root() / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / "cr_grt_rft_fifth_s0.json").write_text(json.dumps(out, indent=1, default=float))
    print("VERDICT", out["verdict"], out["beside"], flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["train", "forward", "score"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--booked-h", type=float, help="default: booked_h()")
    ap.add_argument("--split", choices=["val", "test"])
    ap.add_argument("--version", default="det-gt-v1-dev")
    a = ap.parse_args()
    {"train": train, "forward": forward, "score": score}[a.what](a)


if __name__ == "__main__":
    os.environ.setdefault("JAXTYPING_DISABLE", "1")
    main()
