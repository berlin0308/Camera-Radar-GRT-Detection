"""Real-world detection benchmark v1 (docs/designs/rw-benchmark.md, pre-registered before any head output was matched to these labels).

v5 detectors (fold fifth, seed 0, existing checkpoints) on det-gt-rw-A-v1 and det-gt-rw-B-v1. Descriptive: no bar, no outcome word.

Stages (one batch per call where a stage reads a capture root; IQ1M_DATA is set by this script from configs, never by hand):
  check     every input the forwards need exists for every label row (frames, CFAR meta, GRT maps, tokens), per batch
  prep      CPU, batch B only: KISS-ICP pose linked as _radar/pose.npz, camera cylinder images (sbev.frames_v4.write_group) and 5-sweep CFAR meta
            (bev/cfar_to_bev.py --meta) on B's label rows, into B's root as realworld/v4_prepare.py built batch A's
  store     the benchmark store data_s4/realworld_bench: read-only links cache/{frames,cfar_meta}/clean/<trace> -> each root's scoreboard_v4 cache
  grt       GPU: GRT occ2d probability for batch B's traces (bev/grt_to_bev.py; batch A's exist)
  tokens    GPU: GRT occ2d decoder tokens on each batch's label rows (bev/grt_tokens_rows.py --variant clean)
  forward   GPU: per column and batch, pre-NMS detections on the label rows (sbev.forward_v5.run_pass's code with 2 loader workers) -> store
            det/<column>/rw_clean/<trace>/det.npz (sbev.det_decode.save_det)
  opoints   CPU, development root: each column's NMS radius chosen on fifth validation (sbev.gate_v5.choose_nms) -> store/nms.json
  score     CPU: the tables of the pre-registration -> docs/results/rw-benchmark-v1.json, -rows.json (the .md is written by hand from the json)
GPU stages run only on a compute-12.0 GPU (Blackwell, as v5's formal forwards), with a per-process memory fraction, and are booked on the ledger line `rwdet`
(stop RWDET_STOP_H = batch A's 0.395 + this benchmark's 1.0).

  python realworld/rw_bench.py check|prep|store|grt|tokens|forward|opoints|score [--batch A|B] [--columns ...] [--device cuda:0]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = str(min(int(os.environ.get(_v, "8")), 8))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

PREREG = REPO / "docs/designs/rw-benchmark.md"
PREREG_SHA256 = "cf26759ab28155c9e888f11195e2cd69b985635c311824b7609e5a8e2e60b2f6"     # the committed pre-registration (c6fda772)
SETS = {"A": ("realworld_v4", "det-gt-rw-A-v1"), "B": ("realworld_B", "det-gt-rw-B-v1")}
CONDITION = {"2026-10-29": "day", "2026-11-03": "dusk", "2026-11-05": "night", "2026-11-15": "night"}
COLUMNS = ("c", "cr_tok", "cr_cfar_1", "cr_grt", "cr_cfar")
NAMES = {"c": "C", "cr_tok": "C+R-tok", "cr_cfar_1": "C+R-CFAR-1", "cr_grt": "C+R-GRT", "cr_cfar": "C+R-CFAR"}
HEADLINE = ("cr_tok", "c")
FOLD, SEED, ROW = "fifth", 0, "rw_clean"
RWDET_STOP_H = 1.395
MEM_FRACTION = 0.46                     # 45 GB of the 97.9 GB card (main's cap)
ROW_SETS = (("A day", "A", "day"), ("A dusk", "A", "dusk"), ("A night", "A", "night"), ("A all", "A", None), ("B night", "B", None),
            ("A night + B (pooled, descriptive)", "AB", "night"))


def sweep() -> Path:
    from iq1m_paths import SWEEP_DATA
    return SWEEP_DATA


def root_of(batch: str) -> Path:
    return sweep() / SETS[batch][0]


def store() -> Path:
    return sweep() / "realworld_bench"


def cond_of(trace: str) -> str:
    return CONDITION[trace.split("/")[1][:10]]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----- labels (pure readers of a frozen set) -----

def verify_set(d: Path) -> list:
    """Problems of a frozen real-world label set: output hashes and the det-v1 config hash recorded per file (empty = OK)."""
    man = json.load(open(d / "MANIFEST.json"))
    bad = [f for f, h in man["outputs"].items() if not (d / f).exists() or sha(d / f) != h]
    rec = man["config_sha256"]
    if rec.get("configs/det_protocol.yaml") != sha(REPO / "configs/det_protocol.yaml"):
        bad.append("configs/det_protocol.yaml changed since the freeze")
    return bad


def load_set(batch: str) -> tuple:
    d = root_of(batch) / "labels/det_gt" / SETS[batch][1]
    bad = verify_set(d)
    if bad:
        raise SystemExit(f"{d}: does not verify: {bad}")
    recs = json.load(open(d / "boxes.json"))
    rows = {t: [int(r) for r in rs] for t, rs in json.load(open(d / "rows.json"))["traces"].items()}
    return recs, rows, {"version": SETS[batch][1], "boxes_sha256": sha(d / "boxes.json"), "manifest_sha256": sha(d / "MANIFEST.json")}


def blocks_for(keys: list, lidar_ts: dict, offset: int = 0) -> tuple:
    """Pure: (trace, row) keys -> {key: block}, 10 s blocks per trace from its first LiDAR time (eval.det_rescore.frame_blocks's rule), traces in sorted
    order, block ids from `offset`; -> (blocks, next offset)."""
    from eval import det_score as S
    out, off = {}, offset
    for t in sorted({t for t, _ in keys}):
        lts = lidar_ts[t]
        rs = [r for tt, r in keys if tt == t]
        b = S.blocks_of(lts[rs], float(lts[0]))
        u = {v: i for i, v in enumerate(np.unique(b))}
        for r, v in zip(rs, b):
            out[(t, r)] = off + u[v]
        off += len(u)
    return out, off


# ----- GPU guard and ledger -----

def check_gpu(device: str) -> None:
    import torch
    cc = ".".join(map(str, torch.cuda.get_device_capability(torch.device(device))))
    if cc != "12.0":
        raise SystemExit(f"{device} has compute capability {cc}: the benchmark forwards run on a Blackwell card only (as v5's formal forwards)")


@contextmanager
def booked(name: str, estimate_h: float):
    from iq1m_paths import env_python
    env = dict(os.environ, V4_ROOT=str(sweep() / "scoreboard_v4"), IQ1M_DATA=str(sweep()))

    def budget(*args):
        subprocess.run([str(env_python("grt")), "-m", "sbev.budget", *args, "--file", "rwdet", "--approved", str(RWDET_STOP_H)], cwd=REPO, env=env, check=True)
    budget("check", "--stop", str(RWDET_STOP_H), "--margin", str(estimate_h))
    t0 = time.time()
    try:
        yield
    finally:
        budget("add", "--stage-name", f"rw-benchmark {name}", "--seconds", f"{time.time() - t0:.0f}")


def batch_env(batch: str) -> dict:
    env = dict(os.environ, IQ1M_DATA=str(root_of(batch)), IQ1M_STRIDE="4", JAXTYPING_DISABLE="1")
    env.pop("IQ1M_FINAL_RUN", None)
    return env


def label_rows(batch: str) -> dict:
    d = root_of(batch) / "labels/det_gt" / SETS[batch][1]
    return {t: np.array(sorted(int(r) for r in rs), np.int64) for t, rs in json.load(open(d / "rows.json"))["traces"].items()}


# ----- stages -----

def cmd_check(a) -> None:
    out = {}
    for b in a.batches:
        root, rows = root_of(b), label_rows(b)
        miss = {}
        for t, rr in rows.items():
            m = []
            for kind, d in (("frames", root / "scoreboard_v4/cache/frames/clean" / t), ("cfar_meta", root / "scoreboard_v4/cache/cfar_meta/clean" / t)):
                if not (d / "rows.npy").exists():
                    m.append(f"{kind}: none")
                elif not set(rr) <= set(np.load(d / "rows.npy").tolist()):
                    m.append(f"{kind}: {len(set(rr) - set(np.load(d / 'rows.npy').tolist()))} rows missing")
            if not (root / "cache/radar_bev/clean" / t / "prob.npy").exists():
                m.append("grt map: none")
            tok = root / "cache/grt_tokens/occ2d_small/scale/clean" / t
            if not (tok / "meta.json").exists() or not set(rr) <= set(np.load(tok / "rows.npy").tolist()):
                m.append("tokens: missing")
            if m:
                miss[t] = m
        out[b] = {"traces": len(rows), "rows": int(sum(map(len, rows.values()))), "missing": miss}
    print(json.dumps(out, indent=1))


def cmd_prep(a) -> None:
    from iq1m_paths import FULL_DATA, env_python
    if a.batches != ["B"]:
        raise SystemExit("prep is for batch B (batch A's inputs were built by realworld/v4_prepare.py)")
    root, rows, env = root_of("B"), label_rows("B"), batch_env("B")
    env.update(OMP_NUM_THREADS="4", JAX_PLATFORMS="cpu")
    rd = store() / "rows/B"
    rd.mkdir(parents=True, exist_ok=True)
    for t, rr in rows.items():
        cap = t.split("/")[1]
        pose = FULL_DATA / "results/realworld/pose" / cap / "pose.npz"
        dst = root / "iq1m" / t / "_radar/pose.npz"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(pose)
        f = rd / f"{cap}.npy"
        np.save(f, rr)
        if not (root / "scoreboard_v4/cache/frames/clean" / t / "rows.npy").exists():
            subprocess.run(["nice", "-n", "19", str(env_python("grt")), "-c", "import sys, numpy as np; from sbev.frames_v4 import write_group; "
                            f"print(write_group(('clean', '{t}', np.load(sys.argv[1]), '{root / 'scoreboard_v4'}')))", str(f)], cwd=REPO, env=env, check=True)
        if not (root / "scoreboard_v4/cache/cfar_meta/clean" / t / "rows.npy").exists():
            subprocess.run(["nice", "-n", "19", str(env_python("cfar")), "bev/cfar_to_bev.py", "--meta", "--rows", str(f), "--sweeps", "5", "--az-sign", "-1",
                            "--batch", "4", "--jobs", "4", "--degrade", "clean", "--out", str(root / "scoreboard_v4/cache/cfar_meta/clean"), "--traces", t],
                           cwd=REPO, env=env, check=True)
        print(f"{t}: {len(rr)} rows prepared", flush=True)
    print("PREP DONE", flush=True)


def cmd_store(a) -> None:
    s = store()
    for b in ("A", "B"):
        root = root_of(b)
        for t in label_rows(b):
            for kind in ("frames", "cfar_meta"):
                link = s / "cache" / kind / "clean" / t
                src = root / "scoreboard_v4/cache" / kind / "clean" / t
                if link.is_symlink():
                    assert link.resolve() == src.resolve(), link
                    continue
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(src)
    print(f"store links -> {s}")


def cmd_grt(a) -> None:
    from iq1m_paths import env_python
    check_gpu(a.device)
    for b in a.batches:
        root = root_of(b)
        todo = [t for t in label_rows(b) if not (root / "cache/radar_bev/clean" / t / "prob.npy").exists()]
        if not todo:
            print(f"{b}: GRT maps exist", flush=True)
            continue
        with booked(f"grt_to_bev batch {b}", 0.1):
            subprocess.run(["nice", "-n", "19", str(env_python("grt")), "bev/grt_to_bev.py", "--variant", "clean", "--traces", *todo, "--device", a.device,
                            "--workers", "2"], cwd=REPO, env=batch_env(b), check=True)


def cmd_tokens(a) -> None:
    from iq1m_paths import env_python
    check_gpu(a.device)
    for b in a.batches:
        root, rows = root_of(b), label_rows(b)
        rd = store() / "token_rows" / b
        todo = []
        for t, rr in rows.items():
            f = rd / t / "clean.npy"
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, rr)
            if not (root / "cache/grt_tokens/occ2d_small/scale/clean" / t / "meta.json").exists():
                todo.append(t)
        if not todo:
            print(f"{b}: tokens exist", flush=True)
            continue
        with booked(f"grt_tokens batch {b}", 0.15):
            subprocess.run(["nice", "-n", "19", str(env_python("grt")), "bev/grt_tokens_rows.py", "--variant", "clean", "--rows-dir", str(rd), "--traces", *todo,
                            "--device", a.device, "--batch", "8", "--workers", "2"], cwd=REPO, env=batch_env(b), check=True)


def cmd_forward(a) -> None:
    """Runs in a child per batch (IQ1M_DATA must be the batch's root when sbev is imported)."""
    from iq1m_paths import env_python
    check_gpu(a.device)
    for b in a.batches:
        env = dict(batch_env(b), V5_ROOT=str(store()), SCOREBOARD_ROOT=str(store()), SCOREBOARD_PROFILE="v31")
        todo = [c for c in a.columns if not all((store() / "det" / c / ROW / t / "det.npz").exists() for t in label_rows(b))]
        if not todo:
            print(f"{b}: detections exist", flush=True)
            continue
        with booked(f"forward batch {b} {' '.join(todo)}", 0.1 * len(todo)):
            subprocess.run(["nice", "-n", "19", str(env_python("grt")), str(Path(__file__)), "forward-child", "--batches", b, "--columns", *todo, "--device", a.device],
                           cwd=REPO, env=env, check=True)


def cmd_forward_child(a) -> None:
    import torch
    from torch.utils.data import DataLoader

    from iq1m_paths import DATA
    from scoreboard import store as SB
    from sbev.common_v5 import COLUMNS_V5, code_hashes_v5, fingerprint, sb_root_v5, weight_hashes_v5
    from sbev.data import CLEAN
    from sbev.det_decode import decode_batch, save_det
    (b,) = a.batches
    if DATA.resolve() != root_of(b).resolve() or sb_root_v5().resolve() != store().resolve():
        raise SystemExit("forward-child: IQ1M_DATA / V5_ROOT are not this batch's root and the benchmark store")
    dev = a.device
    torch.cuda.set_per_process_memory_fraction(MEM_FRACTION, torch.device(dev))
    rows = label_rows(b)
    for col in a.columns:
        tok = col == "cr_tok"
        run = sweep() / ("scoreboard_v5/v5x/runs" if tok else "scoreboard_v5/runs") / f"{col}_{FOLD}_s{SEED}"
        cfg = json.load(open(run / "run_config.json"))
        if not (run / "trained.ok").exists() or cfg.get("smoke"):
            raise SystemExit(f"{run}: not a finished run")
        if tok:
            from sbev.data_v5x import RowSetV5x as RowSet
            from sbev.model_v5x import SimpleBEVDetTok
            from sbev.train_v5x import COLUMNS_V5X, weight_hashes_v5x
            from sbev.v5x_equiv import check_weight_code
            check_weight_code(cfg["code"], weight_hashes_v5x(), "v5x")
            kind, model = COLUMNS_V5X[col][1], SimpleBEVDetTok()
        else:
            from sbev.data_v5 import RowSetV5 as RowSet, model_kind_v5
            from sbev.model_v5 import SimpleBEVDet
            if cfg["code"] != weight_hashes_v5():
                raise SystemExit(f"{run}: weight code differs from this checkout")
            kind = COLUMNS_V5[col][1]
            model = SimpleBEVDet(model_kind_v5(kind))
        model = model.to(dev)
        model.load_state_dict(torch.load(run / "final.pt", map_location=dev, weights_only=True))
        model.eval()
        t0, n = time.time(), 0
        for t, rr in rows.items():
            p = store() / "det" / col / ROW / t / "det.npz"
            if p.exists():
                continue
            ts = np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")[rr]
            ds = RowSet([(t, int(r), CLEAN) for r in rr], kind, targets=False)
            dets = []
            with torch.no_grad():                         # sbev.forward_v5.run_pass, with 2 loader workers
                for img, rad, _, kc, kr in DataLoader(ds, batch_size=16, num_workers=2):
                    radar = None if model.kind == "none" else (rad.to(dev).float() / 255.0 if model.kind == "grt" else rad.to(dev).float())
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(img.to(dev), radar, None, kc.float().to(dev), kr.float().to(dev))
                    centre = out["centre"].float()[:, 0].cpu().numpy()
                    masks = torch.sigmoid(out["seg"].float()[:, 1:3]).cpu().numpy()
                    dets += decode_batch(centre, masks)
            save_det(p, rr, ts, dets)
            n += len(rr)
        meta = {"column": col, "batch": b, "run": str(run), "weights_sha256": SB.sha256_file(run / "final.pt"), "gpu": torch.cuda.get_device_name(dev),
                "fingerprint_v5": fingerprint(code_hashes_v5()), "frames": n, "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(store() / "forward_log.jsonl", "a") as f:
            f.write(json.dumps(meta) + "\n")
        print(f"{col} batch {b}: {n} frames in {meta['seconds']}s on {meta['gpu']}", flush=True)
        del model
        torch.cuda.empty_cache()


def cmd_opoints(a) -> None:
    """IQ1M_DATA = the development root (data_s4); V5_ROOT unset (the formal v5 store's validation detections, read only)."""
    from sbev.gate_v5 import choose_nms, val_dets, val_truth
    truth, keys, blocks, nb = val_truth(FOLD, "det-gt-v1-dev")
    out = {"fold": FOLD, "seed": SEED, "labels": "det-gt-v1-dev", "rule": "sbev.gate_v5.choose_nms on fifth validation", "radius_m": {}}
    for col in COLUMNS:
        out["radius_m"][col] = choose_nms(val_dets(col, SEED, FOLD), truth, keys, blocks, nb)
        print(col, out["radius_m"][col], flush=True)
    store().mkdir(parents=True, exist_ok=True)
    (store() / "nms.json").write_text(json.dumps(out, indent=1))


# ----- scoring (pure on loaded inputs; tests drive it with synthetic frames) -----

def table(frames_by_col: dict, truth: dict, blocks: dict, W: np.ndarray, keys: list) -> dict:
    """{column: [(trace, row, dets after NMS)]} on `keys` -> AP and CI per column, group and bucket; paired differences vs C (VRU near)."""
    from eval import det_score as S
    from eval.det_rescore import series_of
    nb = W.shape[1]
    ks = set(keys)
    ser = {c: {bk: series_of([f for f in fr if (f[0], f[1]) in ks], truth, blocks, nb, bk) for bk in ("near", "far", "all")} for c, fr in frames_by_col.items()}
    out = {"ap": {}, "diff_vs_c": {}}
    for c in ser:
        out["ap"][c] = {g: {bk: ap_ci(ser[c][bk][g], W) for bk in ("near", "far", "all")} for g in ("vru", "vehicle")}
    if "c" in ser:
        vc = np.array([ser["c"]["near"]["vru"].value(w) for w in W])
        for c in ser:
            if c == "c":
                continue
            v = np.array([ser[c]["near"]["vru"].value(w) for w in W]) - vc
            out["diff_vs_c"][c] = {"diff": float(ser[c]["near"]["vru"].value() - ser["c"]["near"]["vru"].value()), "ci": [float(x) for x in S.ci(v)]}
    return out


def ap_ci(ser, W: np.ndarray) -> dict:
    """AP and its 95 % interval; None (not 0) where the row set holds no counted GT box of that group and bucket (AP is undefined there)."""
    from eval import det_score as S
    if float(np.sum(ser.nt)) == 0:
        return {"ap": None, "ci": None, "n_gt": 0}
    return {"ap": float(ser.value()), "ci": [float(x) for x in S.ci(np.array([ser.value(w) for w in W]))], "n_gt": int(np.sum(ser.nt))}


def counts(truth: dict, keys: list, blocks: dict) -> dict:
    """Pure: frames, blocks, counted boxes per group and bucket, ignore regions, over keys."""
    import math
    c = {"frames": len(keys), "blocks": len({blocks[k] for k in keys}), "vru_near": 0, "vru_far": 0, "vehicle_near": 0, "vehicle_far": 0, "ignore": 0}
    for k in keys:
        for t in truth[k]:
            if t.kind != "counted":
                c["ignore"] += 1
                continue
            c[f"{t.group}_{'near' if math.hypot(t.x, t.y) < 10.0 else 'far'}"] += 1
    return c


def cmd_score(a) -> None:
    from detect.gt_build import truth_from_records
    from eval import det_score as S
    from sbev.det_decode import load_det
    if sha(PREREG) != PREREG_SHA256:
        raise SystemExit(f"{PREREG} differs from the committed pre-registration")
    nms = json.load(open(store() / "nms.json"))["radius_m"]
    truth, blocks, keys, frames, labels, off = {s: {} for s in ("S0", "S1", "S2", "S3")}, {}, {}, {c: [] for c in COLUMNS}, {}, 0
    for b in ("A", "B"):
        recs, rows, labels[b] = load_set(b)
        for sc in truth:
            truth[sc].update(truth_from_records(recs, sc, rows))
        kb = [(t, r) for t in sorted(rows) for r in rows[t]]
        lts = {t: np.load(root_of(b) / "cache/lidar_bev/clean" / t / "lidar_ts.npy") for t in rows}
        bl, off = blocks_for(kb, lts, off)
        blocks.update(bl)
        keys[b] = kb
        for c in COLUMNS:
            for t in sorted(rows):
                d = load_det(store() / "det" / c / ROW / t / "det.npz")
                for r in rows[t]:
                    frames[c].append((t, r, S.nms([(g, s, x, y, 0.5, 0.5, 0.0) for g, s, x, y in d[r]], nms[c])))
    W = S.boot_weights(off)
    sel = {name: [k for k in (keys["A"] + keys["B"] if bset == "AB" else keys[bset]) if cond is None or cond_of(k[0]) == cond]
           for name, bset, cond in ROW_SETS}
    out = {"prereg_sha256": PREREG_SHA256, "labels": labels, "nms_radius_m": nms, "scoring": "S0", "resamples": int(W.shape[0]), "blocks_total": off,
           "forward_log": [json.loads(x) for x in (store() / "forward_log.jsonl").read_text().splitlines()], "row_sets": {}}
    for name, ks in sel.items():
        r = {"counts": counts(truth["S0"], ks, blocks), **table(frames, truth["S0"], blocks, W, ks)}
        r["headline_by_scoring"] = {}
        for sc in ("S0", "S1", "S2", "S3"):
            t = table({c: frames[c] for c in HEADLINE}, truth[sc], blocks, W, ks)
            r["headline_by_scoring"][sc] = t["diff_vs_c"][HEADLINE[0]]
        out["row_sets"][name] = r
        h = r["diff_vs_c"][HEADLINE[0]]
        print(f"{name}: {r['counts']}  C+R-tok - C (VRU near) {h['diff']:+.3f} [{h['ci'][0]:+.3f}, {h['ci'][1]:+.3f}]", flush=True)
    res = REPO / "docs/results"
    (res / "rw-benchmark-v1.json").write_text(json.dumps(out, indent=1))
    flat = []
    for name, r in out["row_sets"].items():
        for c, gb in r["ap"].items():
            for g, bb in gb.items():
                for bk, v in bb.items():
                    flat.append({"row_set": name, "column": c, "model": NAMES[c], "group": g, "bucket": bk, "n_gt": v["n_gt"],
                                 "ap": None if v["ap"] is None else round(v["ap"], 4), "ci_low": None if v["ci"] is None else round(v["ci"][0], 4),
                                 "ci_high": None if v["ci"] is None else round(v["ci"][1], 4)})
        for c, v in r["diff_vs_c"].items():
            flat.append({"row_set": name, "column": c, "model": f"{NAMES[c]} - C", "group": "vru", "bucket": "near", "diff": round(v["diff"], 4),
                         "ci_low": round(v["ci"][0], 4), "ci_high": round(v["ci"][1], 4)})
    (res / "rw-benchmark-v1-rows.json").write_text(json.dumps({"benchmark": "rw-benchmark-v1", "descriptive": True, "scoring": "S0", "rows": flat}, indent=1))
    print("->", res / "rw-benchmark-v1.json", res / "rw-benchmark-v1-rows.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["check", "prep", "store", "grt", "tokens", "forward", "forward-child", "opoints", "score"])
    p.add_argument("--batches", nargs="+", default=["A", "B"], choices=["A", "B"])
    p.add_argument("--columns", nargs="+", default=list(COLUMNS), choices=list(COLUMNS))
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    if a.cmd in ("grt", "tokens", "forward", "forward-child") and os.environ.get("CUDA_VISIBLE_DEVICES") in (None, ""):
        raise SystemExit("set CUDA_VISIBLE_DEVICES (with CUDA_DEVICE_ORDER=PCI_BUS_ID) to the one GPU this run may use")
    os.nice(19)
    {"check": cmd_check, "prep": cmd_prep, "store": cmd_store, "grt": cmd_grt, "tokens": cmd_tokens, "forward": cmd_forward, "forward-child": cmd_forward_child,
     "opoints": cmd_opoints, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
