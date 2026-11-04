"""Protocol v3.1 gate 3: the training path did not change (docs/designs/baselines-clean-split.md "Gates").

  python scripts/v31_train_gate.py --out reports/gate3.json

Runs 100 g1r steps on one explicit development-only frame list with this code and with the code at 706f852 (`git archive` into a temporary folder), in separate processes, and compares
the logged losses. Also: the training batches do not depend on the number of loader workers, and drop_channels equals build_input with those sensors dropped, for the three input layouts.
No final-fold trace is read: the frame list comes from the corrected fold_items, in both processes.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = "706f852"
ONE = """
import json, sys
from pathlib import Path
import numpy as np, torch, yaml
sys.path.insert(0, sys.argv[1])
import fusion.g1_protocol as G1
from fusion.dataset import TraceCache, fov_columns
from iq1m_paths import CACHE
items = [tuple(x) for x in json.load(open(sys.argv[2]))]
val = items[-64:]; train = items[:-64]
fc = yaml.safe_load(open(Path(sys.argv[1]) / "configs/fov.yaml")); fov = fov_columns(fc["az_min"], fc["az_max"])
torch.manual_seed(0); dev = "cuda:0"
caches = {t: TraceCache(CACHE, t) for t in {x[0] for x in items}}
m = G1.build(G1.CFG["model"], G1.INPUTS).to(dev)
m.aux_weight = float(G1.CFG["model"].get("aux_weight", 0.3)); m.gate_weight = 0.0; m.gate_tau = 0.5; m.gate_pos = 9.0
G1.CFG["train"]["val_every"] = 10**6
out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
from scripts.t2_scale_assign import grt_train
G1.train(m, caches, train, val, fov, 0, 100, out, dev, set(grt_train()))
"""


def frame_list(path: Path) -> list:
    from fusion.token_adapter_scale import MIX, fold_items
    train, _, _ = fold_items("fifth")
    per, rng = {}, __import__("numpy").random.default_rng(0)
    for x in train:
        per.setdefault(x[2], []).append(x)
    items = []
    for s in MIX:   # every scenario the sampler asks for
        idx = rng.permutation(len(per[s]))[:60]
        items += [per[s][int(k)] for k in idx]
    items = [items[int(k)] for k in rng.permutation(len(items))]
    path.write_text(json.dumps(items))
    return items


def losses(root: Path) -> dict:
    return {r["step"]: r["loss"] for r in map(json.loads, open(root / "log.jsonl")) if "loss" in r}


def workers_check(items: list) -> bool:
    import numpy as np
    import torch
    import yaml
    from torch.utils.data import DataLoader
    import fusion.g1_protocol as G1
    from fusion.dataset import TraceCache, fov_columns
    from iq1m_paths import CACHE
    from scripts.t2_scale_assign import grt_train
    train = items[:64]
    fc = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    fov = fov_columns(fc["az_min"], fc["az_max"])
    caches = {t: TraceCache(CACHE, t) for t in {x[0] for x in train}}
    mem = G1.FrameMemory(caches, train)
    draws = np.arange(64)
    ds = G1.TrainSet(mem, caches, train, draws, fov, 0, set(grt_train()))
    a, b = [[x for x, _ in DataLoader(ds, batch_size=16, shuffle=False, num_workers=n)] for n in (2, 16)]
    return all(torch.equal(x, y) for x, y in zip(a, b))


def drop_check(items: list) -> dict:
    import numpy as np
    import torch
    import yaml
    from fusion import g1_protocol as G1
    from fusion.dataset import TraceCache, build_input, fov_columns, to_uint8
    from iq1m_paths import CACHE
    fc = yaml.safe_load(open(REPO / "configs/fov.yaml"))
    fov = fov_columns(fc["az_min"], fc["az_max"])
    rng, out = np.random.default_rng(0), {}
    os.environ.pop("IQ1M_ENTROPY_OVERLAY", None)
    held = [x for x in items if x[0].startswith(("outdoor/shadyside.central", "bike/ptbreeze"))]
    for recipe in ("g1r_v1", "v31_raf", "v31_entropy"):
        G1.use_recipe(REPO / "configs/fusion" / f"{recipe}.yaml")
        ok = True
        for k in rng.integers(0, len(held), 8):
            t, r, s = held[int(k)]
            c = TraceCache(CACHE, t)
            spec = G1.spec_of(s)
            if G1.INPUTS == "entropy":   # entropy of u_* comes later: its channel layout is what this checks, on the filtered cache that has it
                spec = {**spec, "lidar": spec["lidar"].replace("u_", "g_")}
            full = to_uint8(build_input(c, r, spec, fov, frozenset(), G1.INPUTS, c.time(r)))[None]
            for drop in (("lidar",), ("camera",), ("camera", "lidar"), ("radar",)):
                ref = to_uint8(build_input(c, r, spec, fov, frozenset(drop), G1.INPUTS, c.time(r)))
                ok = ok and torch.equal(G1.drop_channels(full, drop)[0], ref)
        out[recipe] = bool(ok)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        items = frame_list(tmp / "items.json")
        old = tmp / "old"
        old.mkdir()
        subprocess.run(f"git -C {REPO} archive {BASE} fusion scoreboard configs eval bev augment iq1m_paths.py scripts/t2_scale_assign.py detect | tar -x -C {old}", shell=True, check=True)
        (old / "GRT").symlink_to(REPO / "GRT")    # the pinned submodule's trace lists; the submodule is not what is compared
        (tmp / "one.py").write_text(ONE)
        env = {k: v for k, v in os.environ.items() if k not in ("SCOREBOARD_PROFILE", "IQ1M_FINAL_RUN")}
        res = {}
        for name, code in (("new", REPO), ("old", old)):
            subprocess.run([sys.executable, str(tmp / "one.py"), str(code), str(tmp / "items.json"), str(tmp / f"run_{name}")], check=True, env=env, cwd=code)
            res[name] = losses(tmp / f"run_{name}")
        rel = max(abs(res["new"][k] - res["old"][k]) / max(abs(res["old"][k]), 1e-9) for k in res["old"])
        same_steps = set(res["new"]) == set(res["old"]) and len(res["old"]) > 0
        wk = workers_check(items)
        dc = drop_check(items)
    out = {"pass": bool(same_steps and rel <= a.tol and wk and all(dc.values())), "steps_logged": sorted(res["old"]), "loss_relative_difference_max": rel, "tol": a.tol, "workers_2_vs_16_equal": wk, "drop_channels": dc, "base": BASE, "old_losses": res["old"], "new_losses": res["new"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if "losses" not in k}), flush=True)
    if not out["pass"]:
        raise SystemExit("gate 3 failed")


if __name__ == "__main__":
    main()
