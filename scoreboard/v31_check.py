"""Protocol v3.1: is the table complete and does every number trace to a clean run? (docs/designs/baselines-clean-split.md "Stage graph"). Exits non-zero on any problem.

  python -m scoreboard.v31_check --scope core --seeds 0      # rows 1-5
  python -m scoreboard.v31_check --scope all --seeds 0 1

Expected = method x mode x row's key x fold x seed x trace, minus reports/cuts.json entries ({"method": ..., "seed": ..., optional "mode", "row", "reason"}).
Also: frame counts, the weights behind each shard, the parent of each CAPRA (R+C+L), each record's threshold against opoints.json, no final-trace path, floor sanity, the recipe each head trained on, no change since the gates to the files that decide frames but are not hashed (AFTER_GATES).
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from fusion.dev_split import FINAL_TRACES
from scoreboard import store
from scoreboard.defs import DATA, FOLDS, FOVM, PROFILE, ROOT, SCEN, V31_MODES, input_key, run_dir, threshold_level, to_full, unpack
from scoreboard.forward import Out, plan, recipe_of, test_stride
from scoreboard.load import logit_folder, manifest, record_path
from scoreboard.store import LogitReader
from scoreboard.v31 import FLOOR_R1, FLOORS, FloorSource, floor_score, score_levels

CORE = ("raa_rc", "raa_rcl", "ralf")


def cuts() -> list:
    f = ROOT / "reports/cuts.json"
    return json.load(open(f)) if f.exists() else []


def cut(c: list, method: str, mode: str, row: str, seed: int) -> bool:
    return any(x["method"] == method and x.get("seed", seed) == seed and x.get("mode", mode) == mode and x.get("row", row) == row for x in c)


def check_run(method: str, fold: str, seed: int, problems: list) -> None:
    d = run_dir(method, fold, seed)
    f = d / "run_config.json"
    if not f.exists():
        problems.append(f"{d}: no run_config.json")
        return
    c = json.load(open(f))
    if c.get("protocol") != "v3.1" or not c.get("final_free") or FINAL_TRACES & set(c["traces"]):
        problems.append(f"{d}: not a clean v3.1 run: {c.get('protocol')}, final_free {c.get('final_free')}")
    if not method.startswith("raa") and c.get("recipe_sha256") != store.sha256_file(recipe_of(method)):
        problems.append(f"{d}: trained on recipe sha256 {c.get('recipe_sha256')}, {recipe_of(method).name} is now {store.sha256_file(recipe_of(method))}")
    if method == "raa_rcl":
        p = run_dir("raa_rc", fold, seed) / "adapter.pt"
        if c.get("parent") != str(p) or c.get("parent_sha256") != store.sha256_file(p):
            problems.append(f"{d}: parent is {c.get('parent')}, not this store's {p}")


def expected(scope: str, seeds: list, c: list) -> list:
    """(method, mode, key, row, fold, seed, trace)"""
    out = []
    methods = {m: v for m, v in V31_MODES.items() if scope == "all" or m in CORE}
    for fold, traces in FOLDS.items():
        for t in traces:
            for seed in seeds:
                for m, modes in methods.items():
                    for mode in modes:
                        seen = set()
                        for row in SCEN:
                            k = input_key(row, mode)
                            if k not in seen and not cut(c, m, mode, row, seed):
                                seen.add(k)
                                out.append((m, mode, k, row, fold, seed, t))
            for m in FLOORS:
                for mode in ("CR", "CLR"):
                    seen = set()
                    for row in SCEN:
                        k = input_key(row, mode)
                        if k not in seen:
                            seen.add(k)
                            out.append((m, mode, k, row, fold, 0, t))
    return out


# Files that decide frames, inputs or floor logits but are not in store.CODE_FILES: checked against git since the gates instead (comments may change)
AFTER_GATES = ["scripts/t2_scale_assign.py", "eval/availability.py", "augment/lidar_corrupt.py", "bev/entropy.py", "bev/lidar_observability.py", "configs/fusion/*.yaml", "scoreboard/v31.py"]


def check_after_gates(p: dict, problems: list) -> None:
    """No change other than comment lines to AFTER_GATES since plan.json was written, committed or not."""
    repo = str(Path(__file__).resolve().parents[1])
    base = subprocess.run(["git", "-C", repo, "rev-list", "-1", f"--before={p['time']}", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if not base:
        problems.append(f"no commit before the gates' time {p['time']}")
        return
    diff = subprocess.run(["git", "-C", repo, "diff", "--stat", "-I", r"^\s*#", base, "--", *AFTER_GATES], capture_output=True, text=True, check=True).stdout.strip()
    if diff:
        problems.append(f"changed since the gates ({p['time']}, {base[:7]}), not covered by plan.json: {diff}")


def check_shards(want: list, p: dict, problems: list) -> dict:
    hashes, n, gts = {}, 0, {}
    for m, mode, k, row, fold, seed, t in want:
        stride = test_stride(p, None if m in FLOORS else seed)
        f = Out(ROOT / "logits", "test", fold, []).folder(m, mode, seed, k, t)
        if not store.logit_done(f):
            problems.append(f"missing shard {f}")
            continue
        meta = json.load(open(f / "meta.json"))
        gt = gts.get(t) or gts.setdefault(t, len(np.load(DATA / "cache/lidar_bev/clean" / t / "ts.npy")))
        if meta["frames"] != len(range(0, gt, stride)):
            problems.append(f"{f}: {meta['frames']} frames, expected {len(range(0, gt, stride))}")
        if m not in FLOORS:
            w = meta.get("weights_path")
            if not w or not Path(w).is_relative_to(ROOT / "runs"):
                problems.append(f"{f}: weights {w} are outside this store's runs/")
            elif hashes.setdefault(w, store.sha256_file(w)) != meta.get("weights_sha256"):
                problems.append(f"{f}: weights hash differs from {w}")
        n += 1
    return {"shards": n}


def check_records(op: dict, problems: list) -> int:
    """Each record's threshold against opoints.json, and no final-trace path anywhere in the manifest."""
    n = 0
    for line in manifest():
        if any(x.replace("/", "_") in line["path"] or x in line["path"] for x in FINAL_TRACES):
            problems.append(f"final-trace path in the manifest: {line['path']}")
        if line["kind"] != "records" or line["config"].get("op") in ("own", None):
            continue
        cfg = line["config"]
        col, w, fold, seed = cfg["column"], cfg["op"], cfg["fold"], cfg.get("seed")
        e = op[fold]["grt"] if col == "grt" else op[fold][f"s{seed}"][col]
        want = e["r1_old"] if w == "r1old" else e[w]
        if cfg["threshold"] != want:
            problems.append(f"{line['path']}: threshold {cfg['threshold']} but opoints says {want}")
        n += 1
    return n


def floor_sanity(problems: list) -> None:
    """Radar alone through the floor code must be R's own map at R1, on a sample of frames of each fold."""
    for fold, traces in FOLDS.items():
        t = traces[0]
        for row in ("clean", "mud_s3"):
            src = FloorSource(SCEN[row], t, ("radar",))
            prob = np.load(DATA / "cache/radar_bev" / SCEN[row]["radar"] / t / "prob.npy", mmap_mode="r")
            lv = threshold_level(FLOOR_R1)
            for r in range(0, len(prob), max(1, len(prob) // 50)):
                mine = to_full(score_levels(floor_score("floor_mean", src.maps(r))) >= lv)
                if not np.array_equal(mine, (np.asarray(prob[r]) >= 3) & FOVM[:, None]):
                    problems.append(f"floor sanity: {fold} {row} frame {r} differs from R at prob >= 3/255")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scope", default="all", choices=["core", "all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    if PROFILE != "v31":
        raise SystemExit("SCOREBOARD_PROFILE=v31 is required")
    problems = []
    c = cuts()
    want = expected(a.scope, a.seeds, c)
    done = check_shards(want, plan(), problems)
    check_after_gates(plan(), problems)
    for m in {x[0] for x in want if x[0] not in FLOORS}:
        for fold in FOLDS:
            for s in a.seeds:
                check_run(m, fold, s, problems)
    op = json.load(open(ROOT / "opoints.json"))
    nrec = check_records(op, problems)
    rcfar = 0
    for fold, traces in FOLDS.items():
        for t in traces:
            for v in sorted({s["radar"] for s in SCEN.values()}):
                f = record_path("rcfar", "rcfar", next(k for k, s in SCEN.items() if s["radar"] == v), fold, None, t)
                if not f.exists():
                    problems.append(f"missing {f}")
                rcfar += 1
    floor_sanity(problems)
    text = f"# v31_check ({a.scope}, seeds {a.seeds})\n\nExpected test shards {len(want)}; present {done['shards']}. Records with thresholds checked {nrec}. R (CFAR) record files {rcfar}. Cuts {len(c)}. Problems: {len(problems)}.\n\n" + "\n".join(problems[:200]) + "\n"
    store.save_text(ROOT / f"reports/v31_check_{a.scope}.md", "report", text)
    print(text, flush=True)
    if problems:
        raise SystemExit(f"{len(problems)} problems")


if __name__ == "__main__":
    main()
