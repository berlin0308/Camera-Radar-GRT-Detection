#!/usr/bin/env python3
"""
Build a JSON index of Cosmos single-view generation mp4 files grouped by pair_group_id.

Expected filename pattern (under generation/ or tar members):
  {uuid}_{t0}_{t1}_{slot}_{Tag}.mp4

pair_group_id = "{uuid}_{t0}_{t1}" (same time window; multiple slots/tags in one group).

Only groups with at least two mp4 paths are written to pair_groups (training-pool convention).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path


MP4_NAME_RE = re.compile(
    r"^(?P<uuid>.+)_(?P<t0>\d+)_(?P<t1>\d+)_(?P<slot>\d+)_(?P<tag>[^/\\]+)\.mp4$",
    re.IGNORECASE,
)


def _parse_mp4_stem(stem: str):
    m = MP4_NAME_RE.match(stem)
    if not m:
        return None
    g = m.groupdict()
    pair_id = "%s_%s_%s" % (g["uuid"], g["t0"], g["t1"])
    return pair_id, stem


def _add_path(groups: dict[str, list[str]], rel_path: str):
    stem = Path(rel_path).name
    parsed = _parse_mp4_stem(stem)
    if parsed is None:
        return False
    pair_id, _ = parsed
    groups[pair_id].append(rel_path.replace("\\", "/"))
    return True


def scan_directory(root: Path, groups: dict[str, list[str]], stats: dict) -> None:
    root = root.resolve()
    for p in root.rglob("*.mp4"):
        if not p.is_file():
            continue
        stats["num_mp4_seen"] += 1
        try:
            rel = str(p.relative_to(root)).replace("\\", "/")
        except ValueError:
            rel = p.name
        if _add_path(groups, rel):
            stats["num_parsed"] += 1


def scan_tar(tar_path: Path, groups: dict[str, list[str]], stats: dict) -> None:
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = m.name.replace("\\", "/")
            if not name.lower().endswith(".mp4"):
                continue
            stats["num_mp4_seen"] += 1
            stem = Path(name).name
            parsed = _parse_mp4_stem(stem)
            if parsed is None:
                continue
            stats["num_parsed"] += 1
            pair_id, _ = parsed
            groups[pair_id].append(name)


def main():
    parser = argparse.ArgumentParser(description="Build cosmos_single_view_pair_index.json")
    parser.add_argument(
        "--scan",
        type=str,
        nargs="+",
        required=True,
        help="Directories and/or .tar/.tar.gz files to scan (recursively for dirs)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSON path",
    )
    parser.add_argument(
        "--include_singleton_groups",
        action="store_true",
        help="Also list groups with only one mp4 under singleton_pair_groups",
    )
    args = parser.parse_args()

    groups: dict[str, list[str]] = defaultdict(list)
    stats = {
        "num_mp4_seen": 0,
        "num_parsed": 0,
        "sources": list(args.scan),
    }

    for raw in args.scan:
        p = Path(raw).expanduser()
        if not p.exists():
            print("Warning: path does not exist: %s" % p, file=sys.stderr)
            continue
        if p.is_file() and p.suffix.lower() in (".tar", ".gz", ".tgz", ".bz2", ".xz"):
            scan_tar(p, groups, stats)
        elif p.is_dir():
            scan_directory(p, groups, stats)
        else:
            print("Warning: skip unsupported path: %s" % p, file=sys.stderr)

    pair_groups = {k: sorted(set(v)) for k, v in groups.items() if len(set(v)) >= 2}
    singletons = {k: sorted(set(v)) for k, v in groups.items() if len(set(v)) == 1}

    out = {
        "version": 1,
        "pair_groups": pair_groups,
        "stats": {
            **stats,
            "num_groups_any": len(groups),
            "num_groups_ge2": len(pair_groups),
            "num_singleton_groups": len(singletons),
            "unparsed_mp4": stats["num_mp4_seen"] - stats["num_parsed"],
        },
    }
    if args.include_singleton_groups:
        out["singleton_pair_groups"] = singletons

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(
        "Wrote %s: groups_ge2=%d total_mp4=%d parsed=%d"
        % (out_path, len(pair_groups), stats["num_mp4_seen"], stats["num_parsed"])
    )


if __name__ == "__main__":
    main()
