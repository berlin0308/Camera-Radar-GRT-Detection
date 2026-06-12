#!/usr/bin/env python3
"""
Build token-level Cosmos RGB-pair mapping JSON for BEV align training.

Input:
  - cosmos_infos_*.pkl (contains token, lidar_path, etc.)
  - extracted single_view generation mp4 directory (or a prebuilt pair index JSON)

Output:
  - JSON list where each item maps one lidar sample token to two RGB mp4 views
    from the same pair_group_id = "{uuid}_{t0}_{t1}".
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import re
from collections import defaultdict
from pathlib import Path


MP4_NAME_RE = re.compile(
    r"^(?P<uuid>.+)_(?P<t0>\d+)_(?P<t1>\d+)_(?P<slot>\d+)_(?P<tag>[^/\\]+)\.mp4$",
    re.IGNORECASE,
)


def parse_group_from_mp4_name(name: str):
    m = MP4_NAME_RE.match(name)
    if not m:
        return None
    g = m.groupdict()
    return "%s_%s_%s" % (g["uuid"], g["t0"], g["t1"])


def parse_group_from_token(token: str):
    # token format from create_cosmos_infos.py:
    #   "{uuid}_{t0}_{t1}_{frame_id}"
    # split from right to keep uuid underscores safe (uuid itself has '-')
    parts = token.rsplit("_", 1)
    if len(parts) != 2:
        return None, None
    return parts[0], parts[1]


def load_infos(path: Path):
    with open(path, "rb") as f:
        infos = pickle.load(f)
    if not isinstance(infos, list):
        raise ValueError("infos pkl is not a list: %s" % path)
    return infos


def load_pair_groups_from_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if "pair_groups" not in obj or not isinstance(obj["pair_groups"], dict):
        raise ValueError("pair json missing pair_groups dict: %s" % path)
    groups = {}
    for k, v in obj["pair_groups"].items():
        if isinstance(v, list) and len(v) >= 2:
            groups[k] = sorted(set(v))
    return groups


def scan_pair_groups_from_generation_dir(generation_dir: Path):
    groups = defaultdict(list)
    for p in generation_dir.rglob("*.mp4"):
        if not p.is_file():
            continue
        gid = parse_group_from_mp4_name(p.name)
        if gid is None:
            continue
        rel = p.relative_to(generation_dir.parent).as_posix()
        groups[gid].append(rel)
    out = {}
    for gid, items in groups.items():
        uniq = sorted(set(items))
        if len(uniq) >= 2:
            out[gid] = uniq
    return out


def choose_pair(paths, strategy: str, rng: random.Random):
    if strategy == "first2":
        return paths[0], paths[1]
    if strategy == "random2":
        a, b = rng.sample(paths, 2)
        return a, b
    raise ValueError("unknown strategy: %s" % strategy)


def main():
    parser = argparse.ArgumentParser(description="Build token -> (lidar + rgb_pair) json map")
    parser.add_argument("--infos", type=str, required=True, help="Path to cosmos_infos_*.pkl")
    parser.add_argument(
        "--generation_dir",
        type=str,
        default=None,
        help="Path to .../single_view_mp4/generation (if --pair_json is not provided)",
    )
    parser.add_argument(
        "--pair_json",
        type=str,
        default=None,
        help="Optional pair index json from build_cosmos_single_view_pair_index.py",
    )
    parser.add_argument("--output", type=str, required=True, help="Output mapping json")
    parser.add_argument(
        "--pair_select",
        type=str,
        default="first2",
        choices=["first2", "random2"],
        help="How to select view_a/view_b from each group",
    )
    parser.add_argument("--seed", type=int, default=3407, help="Seed used when pair_select=random2")
    args = parser.parse_args()

    infos_path = Path(args.infos).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve()

    if args.pair_json is None and args.generation_dir is None:
        raise ValueError("Provide either --pair_json or --generation_dir")

    if args.pair_json is not None:
        pair_groups = load_pair_groups_from_json(Path(args.pair_json).expanduser().resolve())
    else:
        generation_dir = Path(args.generation_dir).expanduser().resolve()
        pair_groups = scan_pair_groups_from_generation_dir(generation_dir)

    infos = load_infos(infos_path)
    rng = random.Random(args.seed)

    mappings = []
    unmatched = 0
    invalid_token = 0
    for info in infos:
        token = info.get("token")
        lidar_path = info.get("lidar_path")
        if token is None or lidar_path is None:
            continue
        group_id, frame_id = parse_group_from_token(token)
        if group_id is None:
            invalid_token += 1
            continue
        views = pair_groups.get(group_id)
        if not views:
            unmatched += 1
            continue
        view_a, view_b = choose_pair(views, args.pair_select, rng)
        mappings.append(
            {
                "token": token,
                "pair_group_id": group_id,
                "frame_id": frame_id,
                "lidar_path": lidar_path,
                "view_a": view_a,
                "view_b": view_b,
                "num_views_in_group": len(views),
                "all_views": views,
            }
        )

    out = {
        "version": 1,
        "infos_path": str(infos_path),
        "pair_source": str(Path(args.pair_json).expanduser().resolve()) if args.pair_json else str(Path(args.generation_dir).expanduser().resolve()),
        "pair_select": args.pair_select,
        "num_infos_total": len(infos),
        "num_mapped": len(mappings),
        "num_unmatched_group": unmatched,
        "num_invalid_token": invalid_token,
        "mappings": mappings,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(
        "Wrote %s | mapped=%d/%d unmatched=%d invalid_token=%d"
        % (out_path, len(mappings), len(infos), unmatched, invalid_token)
    )


if __name__ == "__main__":
    main()
