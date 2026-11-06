"""Protocol v3.1 (docs/experiments.md): no development-fold run reads a final-fold trace. No torch here, so CPU workers stay small.

`refuse_final` is called where a trace is opened (fusion.dataset.TraceCache, fusion.token_adapter_scale.Src,
bev.grt_tokens_rows.rows_loader, scoreboard.defs). A final-fold run has to set IQ1M_FINAL_RUN=1 on purpose; nothing in the
repo sets it.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

FINAL_TRACES = frozenset({"outdoor/shadyside.west", "bike/edgewood.back", "bike/edgewood.out"})
FINAL_LOCATIONS = frozenset({"shadyside.west", "edgewood"})


def final_run() -> bool:
    return os.environ.get("IQ1M_FINAL_RUN") == "1"


def refuse_final(traces) -> list:
    """Raises if a final-fold trace is about to be read, unless this process is a declared final-fold run. Returns the traces."""
    traces = [traces] if isinstance(traces, str) else list(traces)
    bad = FINAL_TRACES & set(traces)
    if bad and not final_run():
        raise ValueError(f"final-fold traces must not be read in a development run: {sorted(bad)} (protocol v3.1)")
    return traces


def dev_train_traces(locations: dict, fold: str) -> list:
    """The traces a development fold may use for training, validation and threshold selection: every location but the fold's,
    without the final locations. A final fold has no such list here: its run is not part of the development protocol."""
    if fold in FINAL_LOCATIONS and not final_run():
        raise ValueError(f"{fold} is a final fold: not a development run (protocol v3.1)")
    return [t for loc, ts in locations.items() if loc != fold for t in ts if t not in FINAL_TRACES]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, obj) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def row_hash(items: list) -> str:
    return hashlib.sha256("\n".join(f"{t} {r} {s}" for t, r, s in items).encode()).hexdigest()


def write_run_config(run_dir, train: list, val: list, test: list, parent=None, recipe=None, **extra) -> dict:
    """What a protocol v3.1 run consumed, so a report can refuse a record that does not trace to it. Raises on a final-fold trace."""
    run_dir = Path(run_dir)
    traces = sorted({x[0] for x in train} | {x[0] for x in val})
    refuse_final(traces)
    refuse_final(test)
    repo = Path(__file__).resolve().parents[1]
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = {"protocol": "v3.1", "commit": commit, "traces": traces, "test": list(test), "train_frames": len(train), "val_frames": len(val), "train_rows_sha256": row_hash(train), "val_rows_sha256": row_hash(val),
           "final_free": not (FINAL_TRACES & (set(traces) | set(test))), "parent": str(parent) if parent else None, "parent_sha256": sha256_file(parent) if parent else None,
           "recipe": str(recipe) if recipe else None, "recipe_sha256": sha256_file(recipe) if recipe else None, **extra}
    atomic_json(run_dir / "run_config.json", cfg)
    return cfg
