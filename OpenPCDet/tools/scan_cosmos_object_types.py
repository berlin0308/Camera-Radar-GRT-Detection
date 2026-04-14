"""Scan all_object_info tars for raw object_type strings (sampled for speed)."""
import argparse
import json
import multiprocessing as mp
import random
import tarfile
from collections import Counter
from pathlib import Path


def _process_tar(tar_path: Path, max_json_per_tar: int) -> tuple[Counter, int, int]:
    c = Counter()
    parsed = 0
    errors = 0
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            n = 0
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".all_object_info.json"):
                    continue
                if n >= max_json_per_tar:
                    break
                n += 1
                try:
                    data = json.loads(tf.extractfile(m).read().decode("utf-8"))
                except Exception:
                    errors += 1
                    continue
                if not isinstance(data, dict):
                    continue
                parsed += 1
                for obj in data.values():
                    if not isinstance(obj, dict):
                        continue
                    ot = obj.get("object_type", obj.get("ObjectType"))
                    if ot is None:
                        c["<None>"] += 1
                    else:
                        c[str(ot)] += 1
    except Exception:
        errors += 1
    return c, parsed, errors


def _worker(args):
    tar_path, max_json = args
    return _process_tar(Path(tar_path), max_json)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data_path",
        type=Path,
        default=Path("/home/nas/polin/cmu-berlin/MSCV-Capstone/data/cosmos_drive_dreams"),
    )
    p.add_argument("--sample_tars", type=int, default=800, help="Number of tars to sample")
    p.add_argument("--max_json_per_tar", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    root = args.data_path / "all_object_info"
    tars = sorted(root.glob("*.tar"))
    if not tars:
        print("No tars under", root)
        return
    random.seed(args.seed)
    sample = random.sample(tars, min(args.sample_tars, len(tars)))
    work = [(str(t), args.max_json_per_tar) for t in sample]

    total = Counter()
    parsed = 0
    errors = 0
    if args.jobs <= 1:
        for w in work:
            c, pr, er = _worker(w)
            total.update(c)
            parsed += pr
            errors += er
    else:
        with mp.Pool(args.jobs) as pool:
            for c, pr, er in pool.imap_unordered(_worker, work, chunksize=4):
                total.update(c)
                parsed += pr
                errors += er

    print("tars in dir:", len(tars), "sampled:", len(sample), "json frames parsed:", parsed, "tar/json errors:", errors)
    print("distinct object_type strings:", len(total))
    for k, v in total.most_common(80):
        print(f"  {k!r}: {v}")


if __name__ == "__main__":
    main()
