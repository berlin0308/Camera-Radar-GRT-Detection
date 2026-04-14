"""Count object_type over all all_object_info tars; write JSON (spawn pool avoids fork issues on NFS)."""
from __future__ import annotations

import json
import multiprocessing as mp
import tarfile
from collections import Counter
from pathlib import Path


def _one_tar(tar_path: str) -> dict[str, int]:
    c: Counter[str] = Counter()
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".all_object_info.json"):
                    continue
                try:
                    data = json.loads(tf.extractfile(m).read().decode("utf-8"))
                except Exception:
                    continue
                if not isinstance(data, dict):
                    continue
                for obj in data.values():
                    if not isinstance(obj, dict):
                        continue
                    ot = obj.get("object_type", obj.get("ObjectType"))
                    if ot is None:
                        c["<missing_object_type>"] += 1
                    else:
                        c[str(ot)] += 1
    except Exception:
        pass
    return dict(c)


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--data_path",
        type=Path,
        default=Path("/home/nas/polin/cmu-berlin/MSCV-Capstone/data/cosmos_drive_dreams"),
    )
    p.add_argument("--out_json", type=Path, default=None)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    root = args.data_path / "all_object_info"
    tars = sorted(str(t) for t in root.glob("*.tar"))
    out = args.out_json or (args.data_path / "cosmos_object_type_counts_raw.json")

    ctx = mp.get_context("spawn")
    total: Counter[str] = Counter()
    with ctx.Pool(args.workers) as pool:
        for i, part in enumerate(pool.imap_unordered(_one_tar, tars, chunksize=16), 1):
            total.update(part)
            if i % 200 == 0:
                print("tars", i, "/", len(tars), flush=True)

    out_dict = {
        "source": str(root),
        "num_clip_tars": len(tars),
        "counts_by_object_type": dict(sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))),
        "total_object_instances": int(sum(total.values())),
    }
    out.write_text(json.dumps(out_dict, indent=2), encoding="utf-8")
    print("wrote", out)
    print("total instances", out_dict["total_object_instances"])


if __name__ == "__main__":
    main()
