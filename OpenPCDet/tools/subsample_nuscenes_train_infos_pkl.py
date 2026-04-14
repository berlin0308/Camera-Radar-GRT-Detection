#!/usr/bin/env python3
"""Build a subset train infos pkl from an existing full train pkl (seconds; no NuScenes re-scan)."""
import argparse
import pickle
from pathlib import Path

import numpy as np


def _load_infos(path: Path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and "infos" in data:
        return data["infos"]
    if isinstance(data, list):
        return data
    raise TypeError("Expected list of infos or dict with key 'infos', got %s" % type(data))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_pkl", type=Path, required=True)
    p.add_argument("--out_pkl", type=Path, required=True)
    p.add_argument("--ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    infos = _load_infos(args.in_pkl)
    n_full = len(infos)
    if n_full == 0:
        raise SystemExit("Input pkl has zero samples")
    r = float(args.ratio)
    if not (0 < r < 1):
        raise SystemExit("ratio must be in (0, 1)")
    n_keep = max(1, int(n_full * r))
    rng = np.random.RandomState(int(args.seed))
    indices = rng.choice(n_full, size=n_keep, replace=False)
    indices.sort()
    sub = [infos[i] for i in indices]

    args.out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_pkl, "wb") as f:
        pickle.dump(sub, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        "Wrote %s (%d / %d train keyframes, ratio=%s, seed=%s)"
        % (args.out_pkl, n_keep, n_full, r, args.seed)
    )


if __name__ == "__main__":
    main()
