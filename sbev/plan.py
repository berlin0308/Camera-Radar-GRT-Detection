"""The pilot store's plan.json and budget (docs/designs/simple-bev-baseline.md, "Scoring"). No gates: no v3.1 weights are involved.

plan.json holds the test stride, store.code_hashes() (the files that decide a v3.1 logit), the sha256 of every sbev file that decides an input, a weight or a logit, and of the vendored
Simple-BEV files, its commit, and the checkpoint's sha256. Training and forwards refuse to run when the code differs from it.

  python -m sbev.plan write            # once, before any training; refuses to replace a plan with other hashes unless --replace
  python -m sbev.plan check
  python -m sbev.plan budget --stop 27 --margin 4     # exits non-zero if ledger + margin passes the stop (GPU-h)
"""
import argparse
import json
import sys
import time
from pathlib import Path

from sbev.common import sb_root

REPO = Path(__file__).resolve().parents[1]
STRIDE = 4
LOGIT_FILES = ("common", "data", "model", "released_init", "frames", "cfar_rows", "train", "forward")   # what decides an input, a weight or a logit
VENDOR_COMMIT = "be46f0ef71960c233341852f3d9bc3677558ab6d"


def hashes() -> dict:
    from scoreboard import store
    from sbev.released_init import CHECKPOINT_SHA256
    sb = {f"sbev/{n}.py": store.sha256_file(REPO / "sbev" / f"{n}.py") for n in LOGIT_FILES}
    vendored = {str(f.relative_to(REPO)): store.sha256_file(f) for p in ("third_party/simple_bev/nets/segnet.py", "third_party/simple_bev/utils/*.py")
                for f in sorted(REPO.glob(p))}
    return {"code": store.code_hashes(), "sbev": sb, "vendored": vendored, "vendored_commit": VENDOR_COMMIT, "checkpoint_sha256": CHECKPOINT_SHA256}


def write(replace: bool) -> None:
    from scoreboard import store
    f = sb_root() / "plan.json"
    new = {"stride": STRIDE, "seed_stride": {}, "skip": [], **hashes(), "gates": "not run: no v3.1 weights are involved (docs/designs/simple-bev-baseline.md)"}
    if f.exists():
        old = json.load(open(f))
        same = {k: old.get(k) for k in hashes()} == {k: new[k] for k in hashes()}
        if same:
            print("plan.json unchanged", flush=True)
            return
        if not replace:
            raise SystemExit(f"{f} holds other hashes: a code change after a run started. Rerun with --replace only if no logit was written with the old code")
        (sb_root() / "reports").mkdir(parents=True, exist_ok=True)
        with open(sb_root() / "reports/plan_history.jsonl", "a") as h:
            h.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "replaced": old}) + "\n")
    store.save_json(f, "plan", {**new, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"plan.json written: {f}", flush=True)


def check() -> None:
    f = sb_root() / "plan.json"
    if not f.exists():
        raise SystemExit(f"{f} is missing: python -m sbev.plan write")
    old, new = json.load(open(f)), hashes()
    diff = []
    for k, v in new.items():
        if isinstance(v, dict):
            diff += [f"{k}:{p}" for p in sorted(set(v) | set(old.get(k) or {})) if v.get(p) != (old.get(k) or {}).get(p)]
        elif old.get(k) != v:
            diff.append(k)
    if diff:
        raise SystemExit(f"code differs from plan.json: {diff}")


def budget(stop_h: float, margin_h: float) -> None:
    from scoreboard import store
    h = store.gpu_hours()
    print(f"ledger {h:.2f} GPU-h, margin {margin_h}, stop {stop_h}", flush=True)
    if h + margin_h > stop_h:
        raise SystemExit(f"budget stop: {h:.2f} + {margin_h} GPU-h passes {stop_h}; needs Po-Lin")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["write", "check", "budget"])
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--stop", type=float, default=27.0)
    ap.add_argument("--margin", type=float, default=0.0)
    a = ap.parse_args()
    {"write": lambda: write(a.replace), "check": check, "budget": lambda: budget(a.stop, a.margin)}[a.what]()
    sys.exit(0)
