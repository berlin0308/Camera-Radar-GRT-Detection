"""Move the shared state outside git from an old project root to a new one (docs/designs/path-migration.md).

  python3 scripts/migrate_root.py plan   --old <old root> --new <project root on disk> --manifest-dir <dir>
  python3 scripts/migrate_root.py apply  ...   (refuses while a queue runner or a driver is running)
  python3 scripts/migrate_root.py verify ...

plan    prints one count per kind of change; writes nothing.
apply   records the queue counts, then for each item copies a backup, appends a line to manifest.jsonl and makes the
        change: symlinks, site-packages path files, bin/ text files, the Python of the openbox environments, queue files.
        A rerun skips finished items and appends only new lines; the manifest is never truncated.
verify  fails unless the old root is gone from what was migrated, no migrated link dangles, the queue counts are unchanged
        and each environment imports its modules.

The targets come from fixed rules, not a tree-wide replacement, so result and cache JSON (provenance) and MSCV-Capstone/video/
are not selected. There is no rollback command: a bad apply is fixed by correcting this script and rerunning it, or by restoring
one file from <manifest-dir>/backup; manifest.jsonl records every previous link target.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.job_queue import load_jobs, state  # noqa: E402  (not iq1m_paths: it checks the current root at import)

ENVS = ("grt", "pcdet", "cfar", "depth", "modal", "openbox", "openbox_mmdet")
PYTHON_ENVS = ("openbox", "openbox_mmdet")  # their interpreter was in a home directory that is gone
PYTHON_VERSION = "3.10.22"
PYTHON_DIR = f"cpython-{PYTHON_VERSION}-linux-x86_64-gnu"
QUEUE_FILES = ("data_s4/queue/jobs.jsonl", "data_s4/queue/t5class.sh", "data_s4/queue/t5class_pr.sh", "data_s4/queue/lost_v1t.py",
               "data_s4/queue/salvage_boxes.py", "data_s4/queue/radar_t_first.py", "data_s4/queue/radar_t_rest.py",
               "data_s4/queue/make_subset_root.py", "data/grade/download.sh")
SITE_GLOBS = ("*.pth", "*.egg-link", "__editable___*_finder.py", "*.dist-info/direct_url.json")
# name -> modules to import, one per line of its check
IMPORTS = {
    "grt": ["nrdk", "roverd", "xwr", "torch"],
    "pcdet": ["torch", "spconv", "pcdet", "pcdet.ops.iou3d_nms.iou3d_nms_cuda", "roverd", "ouster.sdk"],
    "cfar": ["xwr", "imageio_ffmpeg"],
    "depth": ["transformers", "torch"],
    "modal": ["modal"],
    "openbox": ["torch", "sam2"],
    "openbox_mmdet": ["torch", "mmcv", "mmcv.ops.nms", "mmdet", "sam2"],
}


class MigrationError(RuntimeError):
    pass


# ----- what to migrate -----

def old_links(root: Path, old: str) -> list[Path]:
    """Symlinks with a target under the old root, in data/, data_s4/ and the main checkout's data link."""
    found = []
    for tree in ("data", "data_s4"):
        for d, subdirs, files in os.walk(root / tree):
            for name in subdirs + files:
                p = Path(d) / name
                if p.is_symlink() and _under(os.readlink(p), old):
                    found.append(p)
    data_link = root / "MSCV-Capstone/data"
    if data_link.is_symlink() and _under(os.readlink(data_link), old):
        found.append(data_link)
    return sorted(found)


def _under(path: str, old: str) -> bool:
    return path == old or path.startswith(old + "/")


def site_packages(root: Path, env: str) -> list[Path]:
    return sorted((root / "envs" / env).glob("lib/python*/site-packages"))


def text_targets(root: Path, old: str) -> dict[str, list[Path]]:
    """kind -> text files that hold the old root. A file with a NUL byte is left alone (reported by plan)."""
    needle = old.encode()
    targets: dict[str, list[Path]] = {"site_packages": [], "bin": [], "queue": [], "binary_skipped": []}
    for env in ENVS:
        for sp in site_packages(root, env):
            for pattern in SITE_GLOBS:
                targets["site_packages"] += [f for f in sorted(sp.glob(pattern)) if needle in f.read_bytes()]
        bin_dir = root / "envs" / env / "bin"
        if bin_dir.is_dir():
            for f in sorted(bin_dir.iterdir()):
                if f.is_symlink() or not f.is_file():
                    continue
                data = f.read_bytes()
                if needle in data:
                    targets["binary_skipped" if b"\0" in data else "bin"].append(f)
    targets["queue"] = [root / q for q in QUEUE_FILES if (root / q).is_file() and needle in (root / q).read_bytes()]
    return targets


def python_pending(root: Path) -> list[str]:
    """Environments whose bin/python does not point at the installed Python yet."""
    want = _python_link(root)
    pending = []
    for env in PYTHON_ENVS:
        link = root / "envs" / env / "bin/python"
        if (root / "envs" / env).is_dir() and (not link.is_symlink() or os.readlink(link) != want):
            pending.append(env)
    return pending


def _python_link(root: Path) -> str:
    return f"../../_python/{PYTHON_DIR}/bin/python3.10"


def queue_counts(root: Path) -> dict[str, int]:
    queue_root = root / "data_s4"
    counts: dict[str, int] = {}
    for jid in load_jobs(queue_root):
        s = state(queue_root, jid)
        counts[s] = counts.get(s, 0) + 1
    return counts


# ----- apply -----

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Manifest:
    def __init__(self, directory: Path):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, **entry) -> None:
        with open(self.dir / "manifest.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")

    def backup(self, path: Path, root: Path) -> Path:
        """Keep the first copy: a rerun must not replace the original with something already edited."""
        dst = self.dir / "backup" / path.relative_to(root)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst, follow_symlinks=False)
        return dst


def migrate_link(link: Path, root: Path, old: str, new: str, manifest: Manifest) -> None:
    before = os.readlink(link)
    absolute = new + before[len(old):]
    after = os.path.relpath(absolute, link.parent)
    resolved = os.path.normpath(link.parent / after)
    if resolved != os.path.normpath(absolute) or not os.path.lexists(resolved):
        raise MigrationError(f"refusing {link}: its new target {absolute} does not exist")
    manifest.add(kind="symlink", path=str(link), before=before, after=after)
    tmp = link.with_name(link.name + ".migrate_tmp")
    if os.path.lexists(tmp):
        tmp.unlink()
    os.symlink(after, tmp)
    os.replace(tmp, link)


def write_text(path: Path, data: bytes, root: Path, manifest: Manifest, original: bytes) -> None:
    """Backup, manifest line, then an atomic write that keeps the file's mode."""
    backup = manifest.backup(path, root)
    manifest.add(kind="text", path=str(path), sha_before=_sha(original), sha_after=_sha(data), backup=str(backup))
    tmp = path.with_name(path.name + ".migrate_tmp")
    tmp.write_bytes(data)
    shutil.copystat(path, tmp)
    os.replace(tmp, path)


def migrate_text(path: Path, root: Path, old: str, new: str, manifest: Manifest) -> None:
    original = path.read_bytes()
    write_text(path, original.replace(old.encode(), new.encode()), root, manifest, original)


def install_python(root: Path, skip: bool) -> Path | None:
    """The interpreter, installed on the NAS and not in $HOME: losing a home directory is what broke these environments."""
    interpreter = root / "envs/_python" / PYTHON_DIR / "bin/python3.10"
    if not interpreter.exists() and not skip:
        subprocess.run(["uv", "python", "install", PYTHON_VERSION, "--install-dir", str(root / "envs/_python"), "--no-bin"], check=True)
    if interpreter.exists():
        return interpreter
    if skip:
        return None
    raise MigrationError(f"uv did not produce {interpreter}")


def migrate_python(env: str, interpreter: Path, root: Path, manifest: Manifest) -> None:
    link = root / "envs" / env / "bin/python"
    want = _python_link(root)
    resolved = (link.parent / want).resolve()
    if resolved != interpreter.resolve():
        raise MigrationError(f"refusing {link}: {want} resolves to {resolved}, not {interpreter}")
    before = os.readlink(link) if link.is_symlink() else None
    manifest.add(kind="python_link", path=str(link), before=before, after=want)
    tmp = link.with_name("python.migrate_tmp")
    if os.path.lexists(tmp):
        tmp.unlink()
    os.symlink(want, tmp)
    os.replace(tmp, link)

    cfg = root / "envs" / env / "pyvenv.cfg"
    original = cfg.read_bytes()
    lines = [f"home = {interpreter.parent}" if line.split("=")[0].strip() == "home" else line
             for line in original.decode().splitlines()]
    data = ("\n".join(lines) + "\n").encode()
    if data != original:
        write_text(cfg, data, root, manifest, original)


def preflight() -> None:
    # an interpreter running the script, not any shell whose command text merely mentions it
    pattern = r"(python[0-9.]*|bash|sh)[[:space:]]+([^[:space:]]*/)?scripts/(job_queue\.py|run_[a-z0-9_]+\.sh)"
    running = subprocess.run(["pgrep", "-af", pattern], capture_output=True, text=True).stdout.splitlines()
    if running:
        raise MigrationError("a queue runner or a driver is running, refusing to change shared files:\n" + "\n".join(running))


def cmd_plan(a) -> None:
    root, old = Path(a.new), a.old
    targets = text_targets(root, old)
    print(f"symlinks        {len(old_links(root, old))}")
    print(f"bin_text        {len(targets['bin'])}")
    for env in ENVS:
        print(f"  {env:<13} {sum(f.parent.parent.name == env for f in targets['bin'])}")
    print(f"site_packages   {len(targets['site_packages'])}")
    pending = python_pending(root)
    print(f"python_link     {len(pending)}")
    print(f"pyvenv_cfg      {len(pending)}")
    print(f"queue_text      {len(targets['queue'])}")
    print(f"binary_skipped  {len(targets['binary_skipped'])}")
    for f in targets["binary_skipped"]:
        print(f"  {f}")


def cmd_apply(a) -> None:
    root, old, new = Path(a.new), a.old, a.new
    preflight()
    manifest = Manifest(Path(a.manifest_dir))
    counts_file = manifest.dir / "queue_counts.json"
    if not counts_file.exists():
        counts_file.write_text(json.dumps(queue_counts(root), indent=1) + "\n")

    for link in old_links(root, old):       # all dead today, so this cannot make anything worse
        migrate_link(link, root, old, new, manifest)
    targets = text_targets(root, old)
    for path in targets["site_packages"] + targets["bin"]:
        migrate_text(path, root, old, new, manifest)
    pending = python_pending(root)
    if pending:
        interpreter = install_python(root, a.skip_python)
        if interpreter is None:
            print(f"skipped Python for {pending}: no interpreter and --skip-python")
        else:
            for env in pending:
                migrate_python(env, interpreter, root, manifest)
    for path in targets["queue"]:           # last, so a failure above leaves the queue untouched
        migrate_text(path, root, old, new, manifest)
    print(f"done; manifest {manifest.dir / 'manifest.jsonl'}")


# ----- verify -----

def check_imports(root: Path) -> list[str]:
    failures = []
    env_vars = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")} | {"JAXTYPING_DISABLE": "1"}
    for env, modules in IMPORTS.items():
        python = root / "envs" / env / "bin/python"
        code = "import importlib, sys\n" + "".join(f"importlib.import_module({m!r})\n" for m in modules)
        if env == "grt":
            code += "import nrdk, torch\nprint('nrdk', nrdk.__file__, 'gpus', torch.cuda.device_count())\n"
        out = subprocess.run([str(python), "-c", code], capture_output=True, text=True, env=env_vars, cwd=root)
        print(f"{env}: {'ok' if out.returncode == 0 else 'FAILED'} {' '.join(modules)} {out.stdout.strip()}")
        if out.returncode != 0:
            failures.append(f"{env}: {out.stderr.strip().splitlines()[-1] if out.stderr.strip() else 'no output'}")
        activate = subprocess.run(["bash", "-c", f'source "{root}/envs/{env}/bin/activate" && python -c "import sys; print(sys.prefix)"'],
                                  capture_output=True, text=True, env=env_vars)
        if activate.stdout.strip() != str(root / "envs" / env):
            failures.append(f"{env}: python after activate is {activate.stdout.strip()!r}")
    return failures


def cmd_verify(a) -> None:
    root, old = Path(a.new), a.old
    failures = []
    if os.path.lexists(old):
        failures.append(f"the old root {old} exists")
    remaining = old_links(root, old)
    if remaining:
        failures.append(f"{len(remaining)} links still point under the old root, e.g. {remaining[0]}")
    targets = text_targets(root, old)
    for kind in ("site_packages", "bin", "queue"):
        if targets[kind]:
            failures.append(f"{len(targets[kind])} {kind} files still hold the old root, e.g. {targets[kind][0]}")
    pending = python_pending(root)
    if pending and not a.skip_python:
        failures.append(f"Python not migrated for {pending}")

    manifest = Path(a.manifest_dir) / "manifest.jsonl"
    migrated = [json.loads(line) for line in manifest.read_text().splitlines()] if manifest.exists() else []
    for entry in migrated:
        if entry["kind"] == "symlink" and not Path(entry["path"]).exists():
            failures.append(f"migrated link {entry['path']} dangles")
        if entry["kind"] == "text" and os.access(entry["backup"], os.X_OK) and not os.access(entry["path"], os.X_OK):
            failures.append(f"{entry['path']} lost its execute bit")
    other = [d + "/" + n for tree in ("data", "data_s4") for d, subdirs, files in os.walk(root / tree)
             for n in subdirs + files if os.path.islink(d + "/" + n) and not os.path.exists(d + "/" + n)]
    print(f"dangling links in data/ and data_s4/: {len(other)}")
    for p in other[:20]:
        print(f"  {p} -> {os.readlink(p)}")

    counts_file = Path(a.manifest_dir) / "queue_counts.json"
    if counts_file.exists():
        before, after = json.loads(counts_file.read_text()), queue_counts(root)
        print(f"queue counts: before {before}, after {after}")
        if before != after:
            failures.append("queue counts changed")
    else:
        failures.append(f"{counts_file} is missing: apply has not run")

    for pth in site_packages(root, "grt"):
        f = pth / "_editable_impl_nrdk.pth"
        want = root / "MSCV-Capstone/GRT/nrdk/src"
        if f.exists() and f.read_text().strip() != str(want):
            failures.append(f"{f} holds {f.read_text().strip()}, not {want}")

    if not a.skip_imports:
        failures += check_imports(root)
    if failures:
        print("VERIFY FAILED")
        for line in failures:
            print(f"  {line}")
        raise SystemExit(1)
    print("VERIFY OK")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["plan", "apply", "verify"])
    p.add_argument("--old", required=True, help="old project root, as it appears in links and files")
    p.add_argument("--new", required=True, help="project root on disk")
    p.add_argument("--manifest-dir", required=True)
    p.add_argument("--skip-python", action="store_true", help="do not run uv; use an interpreter already in envs/_python, if any")
    p.add_argument("--skip-imports", action="store_true", help="verify: skip the environment import checks")
    a = p.parse_args(argv)
    a.old, a.new = a.old.rstrip("/"), a.new.rstrip("/")
    {"plan": cmd_plan, "apply": cmd_apply, "verify": cmd_verify}[a.command](a)


if __name__ == "__main__":
    try:
        main()
    except MigrationError as e:
        print(f"migrate_root: {e}", file=sys.stderr)
        raise SystemExit(1)
