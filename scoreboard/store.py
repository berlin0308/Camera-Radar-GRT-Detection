"""Output files of the scoreboard: atomic writes, manifest, compressed logit shards. Read side: scoreboard/load.py."""
import fcntl
import hashlib
import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import zstandard

from scoreboard.defs import DEFINITION, N_FOV, N_RNG, PROFILE, REPO, ROOT


def git_commit() -> str:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "scoreboard", "fusion", "eval", "bev", "augment", "configs"], cwd=REPO,
                           capture_output=True, text=True, check=True).stdout.strip()
    return head + ("+dirty" if dirty else "")


_COMMIT = None


def manifest_add(path: Path, kind: str, config: dict | None = None, frames: int | None = None, sha256: str | None = None) -> None:
    """One line per finished output, in this process's own manifest file."""
    global _COMMIT
    _COMMIT = _COMMIT or git_commit()
    path = Path(path)
    if sha256 is None and path.is_file() and path.stat().st_size < 2**28:
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    line = {"path": str(path.relative_to(ROOT)), "kind": kind, "commit": _COMMIT, "definition": DEFINITION, "config": config or {},
            "frames": frames, "bytes": path.stat().st_size if path.is_file() else sum(f.stat().st_size for f in path.rglob("*") if f.is_file()),
            "sha256": sha256, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    d = ROOT / "manifest"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{socket.gethostname()}_{os.getpid()}.jsonl", "a") as f:   # one writer per file: no torn lines on the NAS
        f.write(json.dumps(line, default=str) + "\n")


def save_npz(path: Path, kind: str, config: dict | None = None, frames: int | None = None, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    manifest_add(path, kind, config, frames)


def save_json(path: Path, kind: str, obj, config: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)
    manifest_add(path, kind, config)


def save_text(path: Path, kind: str, text: str, config: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    manifest_add(path, kind, config)


FORWARD_VERSION = 1   # bump when forward.py changes what a logit shard means; finished shards of another version are not reused


class LogitWriter:
    """One map set: uint8 levels [n, N_FOV, N_RNG], one zstd frame per map. Written in a temporary folder renamed at close(), so a
    shard is complete or absent."""

    def __init__(self, folder: Path, rows: np.ndarray, ts: np.ndarray, config: dict, compressor: zstandard.ZstdCompressor | None = None) -> None:
        self.folder, self.rows, self.ts, self.config = Path(folder), np.asarray(rows), np.asarray(ts), config
        self.tmp = self.folder.with_name(f".{self.folder.name}.{socket.gethostname()}.{os.getpid()}.tmp")
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.f = open(self.tmp / "frames.zst", "wb")
        self.cz = compressor or zstandard.ZstdCompressor(level=3)
        self.offsets = [0]
        self.h = hashlib.sha256()

    def add(self, frames: np.ndarray) -> None:
        assert frames.dtype == np.uint8 and frames.shape[1:] == (N_FOV, N_RNG), frames.shape
        for fr in frames:
            b = self.cz.compress(fr.tobytes())
            self.f.write(b)
            self.h.update(b)
            self.offsets.append(self.offsets[-1] + len(b))

    def close(self) -> None:
        self.f.close()
        n = len(self.offsets) - 1
        assert n == len(self.rows), (n, len(self.rows), self.folder)
        np.save(self.tmp / "index.npy", np.asarray(self.offsets, np.int64))
        np.save(self.tmp / "rows.npy", self.rows)
        np.save(self.tmp / "ts.npy", self.ts)
        (self.tmp / "meta.json").write_text(json.dumps({**self.config, "frames": n, "shape": [N_FOV, N_RNG], "definition": DEFINITION, "forward_version": FORWARD_VERSION,
                                                        "encoding": "level = floor((logit + 10) / 0.1), clipped to uint8"}, default=str))
        if self.folder.exists():
            raise FileExistsError(f"{self.folder} exists: a stale shard must be moved aside by hand, not overwritten")
        os.replace(self.tmp, self.folder)
        manifest_add(self.folder / "frames.zst", "logits", self.config, n, self.h.hexdigest())

    def abort(self) -> None:
        self.f.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


CODE_FILES = ["fusion/*.py", "scoreboard/forward.py", "scoreboard/defs.py", "scoreboard/store.py", "scoreboard/metrics.py", "bev/grt_tokens_rows.py", "bev/radar_degraded.py", "augment/radar_degrade.py"]


def code_hashes() -> dict:
    """The sha256 of each file that decides a model or a logit (docs/designs/baselines-clean-split.md "Gates"): recorded when the gates pass, checked by every stage."""
    return {str(f.relative_to(REPO)): sha256_file(f) for p in CODE_FILES for f in sorted(REPO.glob(p))}


def check_code(plan: dict) -> None:
    if plan.get("gate"):     # a gate's own plan: the code is what is being tested
        return
    got, want = code_hashes(), plan.get("code")
    if got != want:
        diff = sorted(k for k in set(got) | set(want or {}) if got.get(k) != (want or {}).get(k))
        raise SystemExit(f"code differs from what passed the gates: {diff}. Rerun the gates (scripts/run_v31.sh prep).")


def logit_done(folder: Path) -> bool:
    """A finished shard of the current definition and forward version. One from another version stops the run."""
    m = Path(folder) / "meta.json"
    if not m.exists():
        return False
    meta = json.loads(m.read_text())
    if meta.get("definition") != DEFINITION or meta.get("forward_version") != FORWARD_VERSION:
        raise RuntimeError(f"{folder} was written by definition {meta.get('definition')} / forward {meta.get('forward_version')}: resolve by hand")
    return True


class LogitReader:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.index = np.load(self.folder / "index.npy")
        self.rows = np.load(self.folder / "rows.npy")
        self.ts = np.load(self.folder / "ts.npy")
        self.f = open(self.folder / "frames.zst", "rb")
        self.dz = zstandard.ZstdDecompressor()

    def __len__(self) -> int:
        return len(self.rows)

    def frame(self, i: int) -> np.ndarray:
        self.f.seek(int(self.index[i]))
        b = self.f.read(int(self.index[i + 1] - self.index[i]))
        return np.frombuffer(self.dz.decompress(b, max_output_size=N_FOV * N_RNG), np.uint8).reshape(N_FOV, N_RNG)

    def close(self) -> None:
        self.f.close()


def _du(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def status_write(sections: dict) -> None:
    """Rewrites STATUS.md from a section -> text dict, kept in status.json so each stage updates only its own section."""
    ROOT.mkdir(parents=True, exist_ok=True)
    state = ROOT / "status.json"
    with open(ROOT / ".status.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cur = json.loads(state.read_text()) if state.exists() else {}
        cur.update(sections)
        tmp = ROOT / f".status.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(cur, indent=1))
        os.replace(tmp, state)
        gb = _du(ROOT) / 1e9
        body = [f"# Scoreboard status ({time.strftime('%Y-%m-%d %H:%M')})\n", "Everything here is exploratory; development folds only.\n",
                f"**Disk:** {gb:.1f} GB of the {DISK_BUDGET_GB:.0f} GB budget.\n"]
        for k in sorted(cur):
            body += [f"## {k}\n", cur[k], ""]
        tmp = ROOT / f".STATUS.{os.getpid()}.tmp"
        tmp.write_text("\n".join(body) + "\n")
        os.replace(tmp, ROOT / "STATUS.md")


GPU_BUDGET_H, DISK_BUDGET_GB = (100.0, 300.0) if PROFILE == "v31" else (40.0, 500.0)
GPU_STOP_H, DISK_STOP_GB = (95.0, 285.0) if PROFILE == "v31" else (38.0, 480.0)     # hard stops, below the approved budget


def gpu_add(stage: str, seconds: float, gpus: int = 1) -> None:
    """Cumulative GPU ledger: wall time of a forward pass times the GPUs it holds, including time blocked on the NAS."""
    d = ROOT / "ledger"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{socket.gethostname()}_{os.getpid()}.jsonl", "a") as f:
        f.write(json.dumps({"stage": stage, "gpu_s": seconds * gpus, "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


def gpu_hours() -> float:
    d = ROOT / "ledger"
    return sum(json.loads(ln)["gpu_s"] for f in d.glob("*.jsonl") for ln in f.read_text().splitlines()) / 3600 if d.exists() else 0.0


def budget_check(margin_h: float = 0.0) -> None:
    """Raises past the hard stops; drivers exit non-zero and print no done line (rule 13). margin_h: GPU-hours that may be in flight."""
    h, gb = gpu_hours(), _du(ROOT) / 1e9
    if h + margin_h >= GPU_STOP_H or gb >= DISK_STOP_GB:
        raise RuntimeError(f"budget stop: {h:.1f} GPU-h (stop {GPU_STOP_H}), {gb:.0f} GB (stop {DISK_STOP_GB}); needs Po-Lin")
