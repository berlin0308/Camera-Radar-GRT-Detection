#!/usr/bin/env python3
"""
Download only the Cosmos tokenizer (Cosmos-Tokenize1-CV8x8x8-720p).
Required for generate_video_single_view.py. The repo is gated; you must:
  1. Accept the license at https://huggingface.co/nvidia/Cosmos-Tokenize1-CV8x8x8-720p
  2. Log in: huggingface-cli login  OR  set HF_TOKEN
Then run from repo root:
  PYTHONPATH=cosmos-transfer1 python scripts/download_tokenizer.py
Or from cosmos-transfer1:
  PYTHONPATH=$(pwd) python scripts/download_tokenizer.py [--output_dir checkpoints]
"""
from __future__ import annotations

import argparse
import os

from huggingface_hub import login, snapshot_download


def main():
    p = argparse.ArgumentParser(description="Download Cosmos tokenizer for single-view generation")
    # Default: Cosmos-Drive-Dreams/cosmos-transfer1/checkpoints (script lives in Cosmos-Drive-Dreams/scripts/)
    _root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    p.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(_root, "cosmos-transfer1", "checkpoints"),
        help="Base dir for checkpoints (default: <repo>/cosmos-transfer1/checkpoints)",
    )
    p.add_argument("--hf_token", type=str, default=os.environ.get("HF_TOKEN"), help="HuggingFace token")
    args = p.parse_args()

    if args.hf_token:
        login(token=args.hf_token)

    repo_id = "nvidia/Cosmos-Tokenize1-CV8x8x8-720p"
    local_dir = os.path.join(os.path.abspath(args.output_dir), "nvidia", "Cosmos-Tokenize1-CV8x8x8-720p")
    os.makedirs(local_dir, exist_ok=True)

    token = args.hf_token
    if not token:
        print("Warning: No HF_TOKEN set. For gated repos, set HF_TOKEN or use --hf_token YOUR_TOKEN")
    print(f"Downloading {repo_id} to {local_dir} ...")
    try:
        snapshot_download(repo_id=repo_id, local_dir=local_dir, token=token)
    except Exception as e:
        if "403" in str(e) or "GatedRepo" in type(e).__name__:
            print("\nAccess denied. You must:")
            print("  1. Open https://huggingface.co/nvidia/Cosmos-Tokenize1-CV8x8x8-720p")
            print("  2. Log in and click 'Agree and access repository' (accept the license)")
            print("  3. Run again with: HF_TOKEN=your_token PYTHONPATH=cosmos-transfer1 python scripts/download_tokenizer.py --output_dir checkpoints")
        raise
    print("Done.")


if __name__ == "__main__":
    main()
