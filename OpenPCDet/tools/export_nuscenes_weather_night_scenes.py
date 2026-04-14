#!/usr/bin/env python3
"""
Export NuScenes trainval scenes/samples tagged from scene descriptions.

Official nuScenes v1.0-trainval metadata uses free-text scene.description.
This script classifies:
  - Rain: case-insensitive whole-word "rain" in description
  - Night: case-insensitive whole-word "night" in description

Fog / Snow: not present as keywords in scene.json descriptions in standard nuScenes;
the output JSON includes empty lists for those with an explanation.

Requires: nuscenes package (for splits.val / splits.train scene name lists).

To produce OpenPCDet val pickles (rain / night) for training or test.py, run from repo root:
  bash scripts/create_nuscenes_val_weather_subsets.sh
  (implements ``create_nuscenes_val_weather_subsets`` in nuscenes_dataset.py)

Usage:
  python export_nuscenes_weather_night_scenes.py \
    --dataroot /path/to/OpenPCDet/data/nuscenes/v1.0-trainval \
    --out /path/to/nuscenes_weather_night_index.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def _whole_word(pattern: str, text: str) -> bool:
    return re.search(rf"\b{pattern}\b", text, flags=re.IGNORECASE) is not None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataroot",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "nuscenes" / "v1.0-trainval",
        help="Folder that contains the inner v1.0-trainval JSON dir (see below).",
    )
    parser.add_argument(
        "--version_dir",
        type=Path,
        default=None,
        help="Path to inner v1.0-trainval containing scene.json (default: dataroot/v1.0-trainval).",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    version_dir = args.version_dir or (args.dataroot / "v1.0-trainval")
    scene_path = version_dir / "scene.json"
    sample_path = version_dir / "sample.json"
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)

    scenes = json.loads(scene_path.read_text())
    samples = json.loads(sample_path.read_text())

    from nuscenes.utils import splits

    val_names = set(splits.val)
    train_names = set(splits.train)

    scene_by_token = {s["token"]: s for s in scenes}
    samples_by_scene: dict[str, list[str]] = defaultdict(list)
    for sp in samples:
        samples_by_scene[sp["scene_token"]].append(sp["token"])

    def bucket(desc: str) -> dict[str, bool]:
        d = desc or ""
        return {
            "rain": _whole_word("rain", d),
            "night": _whole_word("night", d),
            "fog_keyword": _whole_word("fog", d) or _whole_word("mist", d) or _whole_word("haze", d),
            "snow_keyword": _whole_word("snow", d),
        }

    rain_scenes = []
    night_scenes = []
    fog_scenes = []
    snow_scenes = []

    for s in scenes:
        name = s["name"]
        desc = s.get("description", "")
        b = bucket(desc)
        entry = {
            "name": name,
            "token": s["token"],
            "description": desc,
            "nbr_samples": s.get("nbr_samples"),
            "sample_tokens": samples_by_scene.get(s["token"], []),
            "in_official_val": name in val_names,
            "in_official_train": name in train_names,
        }
        if b["rain"]:
            rain_scenes.append(entry)
        if b["night"]:
            night_scenes.append(entry)
        if b["fog_keyword"]:
            fog_scenes.append(entry)
        if b["snow_keyword"]:
            snow_scenes.append(entry)

    def summarize(entries: list[dict]) -> dict:
        n_scenes = len(entries)
        n_samples = sum(len(e["sample_tokens"]) for e in entries)
        val_scenes = [e for e in entries if e["in_official_val"]]
        n_val_samples = sum(len(e["sample_tokens"]) for e in val_scenes)
        return {
            "num_scenes": n_scenes,
            "num_samples": n_samples,
            "num_val_scenes": len(val_scenes),
            "num_val_samples": n_val_samples,
        }

    out = {
        "meta": {
            "scene_json": str(scene_path),
            "sample_json": str(sample_path),
            "notes": [
                "Rain/Night are derived from scene.description text only.",
                "Official nuScenes v1.0-trainval scene descriptions do not use Fog/Snow keywords; "
                "lists fog_from_description / snow_from_description will usually be empty.",
                "For Fog/Snow robust benchmarks, consider nuScenes-C / other weather-corruption sets or external datasets.",
            ],
        },
        "summary": {
            "rain": summarize(rain_scenes),
            "night": summarize(night_scenes),
            "fog_from_description": summarize(fog_scenes),
            "snow_from_description": summarize(snow_scenes),
        },
        "scenes": {
            "rain": rain_scenes,
            "night": night_scenes,
            "fog_from_description": fog_scenes,
            "snow_from_description": snow_scenes,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
