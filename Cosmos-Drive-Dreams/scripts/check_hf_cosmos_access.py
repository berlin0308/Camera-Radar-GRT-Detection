#!/usr/bin/env python3
"""Verify Hugging Face access to nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams."""
from __future__ import annotations

import sys

from huggingface_hub import HfFileSystem

DATASET_REPO = "nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams"


def main() -> int:
    fs = HfFileSystem()
    try:
        fs.ls(f"datasets/{DATASET_REPO}")
    except Exception as e:
        print(f"FAIL: cannot list datasets/{DATASET_REPO}: {e}")
        print()
        print("1) Accept dataset terms (if gated):")
        print(
            "   https://huggingface.co/datasets/nvidia/"
            "PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams"
        )
        print("2) Log in:  huggingface-cli login")
        print("   Or set HF_TOKEN in the environment.")
        return 1
    print(f"OK: Hugging Face can access {DATASET_REPO}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
