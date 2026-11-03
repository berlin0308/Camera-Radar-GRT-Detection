# Project root migration: Berlin to Andy

*   **Author:** berlin0308
*   **Status:** Approved, implemented
*   **Date:** 2026-11-03, revised 2026-11-04 after review

Rules, lanes and project terms are in `CLAUDE.md`.

--------------------------------------------------------------------------------

## Overview

The project root was renamed from `/home/nas/Personal/Berlin` to
`/home/nas/Personal/Andy` with a plain directory rename. The data survived, but
most pipelines no longer run, because the old path is written into code, shell
drivers, symbolic links, Python environments and the job queue.

This design does three things:

*   It makes the repo and its environments work from the new root.
*   It makes code run from a git worktree that worktree's code.
*   It makes a missing root or a dangling result link stop a run rather than
    shrink its results.

The work has two parts that land differently. Repo changes land as one PR from
`eng/path-migration` to `master`. Changes outside git (links, environments, queue
files) are shared with every session and do not appear in the PR, so a script makes
them and writes a manifest first.

```text
/home/nas/Personal/Andy/      the project root
  MSCV-Capstone/              main checkout, on master
  MSCV-Capstone-*/            worktrees, created by main
  data/                       full data root, about 2.8 TB
  data_s4/                    stride-4 data root of the sweep, and the job queue
  envs/                       Python environments
  third_party/                OpenPCDet, OpenBox, mmdetection-openbox, LiDAR_fog_sim
  migrations/                 new: manifest, backups, smoke-run output
```

Paths starting `scripts/`, `tests/`, `configs/`, `bev/` and other code folders are
relative to a checkout. Paths starting `data/`, `data_s4/`, `envs/`, `third_party/`,
`migrations/` and `MSCV-Capstone/` are relative to the project root.

## The Problem

Three failures have one cause: the absolute path of one checkout and one data root
is written in many places.

1.  **Pipelines stop.** 52 tracked files contain the old root. 296 symbolic links
    point at it, and all 296 targets exist under the new root. `import nrdk` and
    `import pcdet` fail in their environments.

2.  **Some path failures are silent.** This can damage results, not just block work.
    *   `scripts/protocol_v3_report.py:58` tests `Path.exists()`, which returns
        false on a dangling link. The function returns `None`, and that report cell
        shows `—` or that Table 5 row disappears, with no error. 128 of the broken
        links are `metrics.npz` files this report reads.
    *   `configs/fusion/default.yaml:10` sets `cache:` to the old root, which
        overrides `IQ1M_DATA`. A scenario is skipped while its cache is missing, so
        a wrong path can shrink a table instead of failing.
    *   11 `run_*.sh` drivers have no `set -e` and continue after a failed `cd`.
        `scripts/run_lidar_u.sh` then still prints `MILESTONE LIDAR_U ALL DONE`.

3.  **Worktrees run the wrong code.** 16 `scripts/run_*.sh` drivers `cd` to the
    fixed main checkout. Under the operating model, Eng and Explore work in
    worktrees, so a driver started from a worktree would run the main checkout's
    code and report it as the branch's result. Replacing `Berlin` with `Andy` does
    not fix this.

A related bug is loud rather than silent: `scripts/protocol_v3_report.py:118` calls
`symlink_to` on a dangling link and raises `FileExistsError`.

**A separate event.** `/home/andy` no longer exists and the current home is
`/home/berlin`. This is not the rename, and it has a different effect: `envs/openbox`
and `envs/openbox_mmdet` have no interpreter, because they pointed at
`/home/andy/.local/share/uv/python/...`, and `rclone` and the Modal token are gone.

A plain text replacement would make imports work again. It would leave failures 2
and 3 in place, and it could not repair the `/home/andy` interpreters.

## Goals

Each goal has a check that can pass or fail. The Verification Plan gives the check.

*   **G1. No runtime use of the old root.** `git grep` for the old root returns only
    historical records. Each remaining mention is listed and justified in the PR.
*   **G2. One place for the root in runtime code.** One file holds the root for
    runtime code. A test fails on any `/home/` path in the code folders. Docs may name
    the root.
*   **G3. Worktree isolation.** A driver started from a worktree runs that worktree's
    repo code, except `nrdk`, which comes from the main checkout's install. Proof: the
    commit recorded by a real run equals the worktree's `HEAD`.
*   **G4. Environments work.** `import nrdk` and `import pcdet` succeed. `grt`, `pcdet`,
    `cfar`, `depth`, `modal`, `openbox` and `openbox_mmdet` each pass their import check.
    Only `video` may be deferred.
*   **G5. A dangling link or a missing root stops the run.** A dangling link raises an
    error in `protocol_v3_report.py`. A missing root or data root stops Python entry
    points and shell drivers at the start, with a message that names the path. A rerun of
    the report has every row of the 2026-10-21 report, and no cell goes from a number to
    `—` or `not finished`.
*   **G6. End-to-end proof.** A small run goes from raw data through `nrdk`, the
    checkpoint and a GPU to a cache and a Chamfer score. Its per-frame result matches
    `data_s4/results/chamfer/R_clean_fov56/outdoor/fifth/metrics.npz` (10,907 frames,
    mean 1.0049 m) within 0.01%. It uses under 1 GPU-hour (rule 7) and writes only to its
    own data root.
*   **G7. Changes outside git are recoverable.** Before each change, the manifest records
    the previous link target or a backup copy, so any change can be undone by hand.
    `envs/_python` is new and has no earlier state.
*   **G8. Docs match.** `CLAUDE.md` has the new paths, `uv` at `/usr/local/bin/uv`, a
    corrected Layout section and the two Operating model changes: EGM commands are typed
    by Po-Lin, and main creates worktrees by hand. Main's dispatch for this PR requested
    the Operating model changes; the rename did not cause them.

## Non-Goals

*   Moving or copying data.
*   Editing `docs/experiments.md`, other historical records, or the 695 result and cache
    JSON files whose old paths are provenance only. No code reads those path values back.
*   Touching `research/det3d-occupancy`, `research/grade-bench` or their worktrees. This
    design lists what they will need.
*   Touching `video/`, `.agents/`, `.claude/commands/` or `.claude/skills/` in the main
    checkout; main's dispatch excludes them. One of the 296 links is inside `video/`, so
    295 links are migrated and that one is reported.
*   Fixing the old `/home/nas/polin/...` links and paths under `GRT/experiments/` and
    other Spring code. That breakage predates this rename.
*   Rebuilding `envs/video`. Only `video/*/work/render.py` uses it. It is reported as
    deferred.
*   Restoring `rclone`, its config or the Modal token. `CLAUDE.md` is corrected and they
    are reported as not done, because Po-Lin must supply the credentials.
*   Making future renames cheap. A later rename would need an edit to `configs/paths.env`,
    a rerun of `scripts/migrate_root.py` and `git worktree repair`. Relative links and the
    single root file are kept because they cost little, not as a goal.
*   Hardening drivers against failures that are not about paths. Drivers without `set -e`
    can still print a milestone after a failed step. This is a known issue for a follow-up
    (see Future Improvements).
*   Changing `available_scenarios` in `fusion/dataset.py`. "This cache is not built yet"
    is a legitimate state that it must keep allowing.
*   Rerunning the 5 failed queue jobs or starting the queue runner.
*   Writing to Notion, merging or enabling auto-merge.

## Critical User Journeys (CUJs)

### CUJ 1: Run a driver from a worktree

*   **Given**: A session works in a worktree on an `eng/*` or `explore/*` branch, with
    `GRT/nrdk` initialized and its code change committed. The worktree may or may not sit
    next to the data.
*   **When**: It starts a driver by any path to the script, from any directory.
*   **Then**: The driver changes to that worktree's root and runs its code, using
    environments from the configured root. `IQ1M_DATA` is honoured if set, so an Explore
    run can use its own data root. The commit is recorded by `bev/grt_to_bev.py` and
    `eval/chamfer_eval.py`. Uncommitted edits are not recorded, so commit before the run.

### CUJ 2: A root or input is missing

*   **Given**: The root directory is missing, or `IQ1M_DATA` names a directory that does not
    exist, or a result link is dangling.
*   **When**: A driver or a Python entry point starts, or the report reads that link.
*   **Then**: It exits non-zero with a message naming the path. It does not print a
    milestone, and it does not write a report with cells missing because of that link.

## Technical Plan (Architecture)

### How paths are found

Code location and data location are found by separate rules, because a worktree may not
sit next to the data.

*   **Code** comes from the location of the running file. Python already does this with
    `REPO = Path(__file__).resolve().parents[1]`. Shell drivers get the same rule from a
    shared preamble.
*   **Data, environments and third-party code** come from one root, read from one tracked
    file.

```text
configs/paths.env   CAPSTONE_ROOT=/home/nas/Personal/Andy
      |                     the environment variable CAPSTONE_ROOT overrides it
      +-----------------------------+
      |                             |
iq1m_paths.py                 scripts/lib/paths.sh
  ROOT, ENVS, THIRD_PARTY       finds REPO from BASH_SOURCE
  FULL_DATA   = ROOT/data       reads the same file, exports CAPSTONE_ROOT
  SWEEP_DATA  = ROOT/data_s4    exits if the root or a set IQ1M_DATA is missing
  DATA  = $IQ1M_DATA or         defines require_dir, does cd "$REPO" || exit 1
          FULL_DATA
  CACHE = $IQ1M_CACHE or
          DATA/cache
  env_python(name)
      |                             |
Python entry points           run_*.sh drivers, eval/run_grt_eval.sh
```

`iq1m_paths.py` stays stdlib-only, because it runs under Python 3.10, 3.12 and the system
Python. `IQ1M_DATA` (the data root), `IQ1M_CACHE` (a local cache mirror) and `IQ1M_STRIDE`
(keep every Nth frame) keep their meaning, so the 72 files that import this module need no
change for that reason. `FULL_DATA` and `SWEEP_DATA` exist because some code means a
specific root regardless of `IQ1M_DATA`. Examples are `calib/self_calibrate.py`,
`scripts/make_subset_root.py` and the Hahner tables in `augment/lidar_fog_hahner.py`.

In an interactive shell, `source configs/paths.env` sets the variable. Sourcing
`scripts/lib/paths.sh` by hand is not needed. Docs name the literal root, because people
and sessions read them directly.

### Symbolic links

Links inside the shared root become relative. A relative link is computed with
`os.path.relpath(target, link.parent)`, and the script refuses to replace a link if the
new one does not resolve to the same file as the expected target. Replacement is atomic:
create a temporary link, then rename it over the old one.

| Links | Count | Result |
|---|---|---|
| `data/iq1m/**/camera/video.avi` | 160 | `../_camera/video.avi` |
| `data_s4/results/chamfer/v3_single_*/**/metrics.npz` | 128 | relative, to the earlier scenario that has the same input |
| `data_s4/{iq1m,iq1m-checkpoints,checkpoints,hf}`, `data_s4/cache/det`, `data_s4/cache/camera_bev_cosmos/clean` | 6 | relative |
| `MSCV-Capstone/data` | 1 | `../data` |
| `MSCV-Capstone/video/.../work/src` | 1 | not touched, reported |

Code that creates links changes the same way, so new links are relative:
`scripts/make_subset_root.py`, `scripts/protocol_v3_report.py`,
`scripts/run_cosmos_q3.sh` and the three `scripts/download_iq1m_*.sh`.
`realworld/ingest.py` already creates a relative link.

Worktrees get no `data` link. Runtime code goes through `iq1m_paths`, and the only code using
`REPO / "data"` is the Spring script `scripts/verify_openpcdet_plan.py`. The one relative
default in a driver, `T=data/cosmos/trial_hr` at `scripts/run_cosmos_q3.sh:17`, moves to
`$CAPSTONE_ROOT`.

### Editable installs and worktrees

The editable installs keep pointing at the main checkout's `GRT/nrdk/src`, with the new root
in their path. A worktree therefore imports `nrdk` from the main checkout, while
`GRT/nrdk/grt` comes from the worktree (`bev/grt_to_bev.py:28`). That split makes no
difference while every checkout uses the pinned commit 682b4fb, and `CLAUDE.md` says not to
edit or bump that submodule. `scripts/smoke_paths.sh` prints `nrdk.__file__` so the split is
visible.

A worktree needs `GRT/nrdk` populated, and `git worktree add` does not do that, so the
worktree procedure gains `git submodule update --init GRT/nrdk`. A submodule checkout in a
worktree is not the second copy `CLAUDE.md` forbids; that rule means vendoring nrdk elsewhere.

`CLAUDE.md:92-93` documents `uv run` against `envs/grt`. `GRT/nrdk/grt/pyproject.toml:23`
declares `nrdk` as an editable path dependency, so a `uv run` sync from a worktree could
rewrite the shared `.pth` to that worktree. This is inferred from the configuration and has
not been tested, since testing it on the shared environment is the risk itself. The command
is replaced with the environment's `bin/python`, which `CLAUDE.md:117` already prescribes,
plus a warning.

### Environment repair

Repair in place wherever the interpreter still works. A rebuild would reinstall pinned wheels
(torch 2.1 with cu121 and `mmcv==2.1.0` in `openbox_mmdet`) and could change versions.

| Env | Interpreter | Files to repair | Plan |
|---|---|---|---|
| `grt` | works | `_editable_impl_nrdk.pth`, `direct_url.json`, 48 in `bin/` | repair |
| `pcdet` | works | `easy-install.pth`, `pcdet.egg-link`, 40 in `bin/` | repair |
| `cfar`, `depth`, `modal` | works | 14, 26 and 13 in `bin/` | repair |
| `openbox` | missing | new Python, `pyvenv.cfg`, `__editable___grounded_sam_2_waymo_1_0_finder.py`, `direct_url.json`, 31 in `bin/` | repair |
| `openbox_mmdet` | missing | new Python, `pyvenv.cfg`, 2 finder files, `openbox_repo.pth`, 2 `direct_url.json`, 28 in `bin/` | repair |
| `video` | works | 117 in `bin/`, 41 of them binary | deferred, reported |
| `mm`, `grade_pylib` | not environments | none | nothing to do |

`bin/` repairs are shebangs and `activate*` files. The stale `VIRTUAL_ENV` in `activate` is
what can make `python` silently fall back to the system Python. Only text files are edited,
and only the root prefix is replaced.

For the two `openbox` environments, Python 3.10.22 is installed with
`uv python install 3.10.22 --install-dir $ROOT/envs/_python --no-bin`. It goes on the NAS
and not in `$HOME`, because losing a home directory is what broke these two. `bin/python`
becomes a relative link to it, and the whole `home` line in `pyvenv.cfg` is replaced, since
that line points under `/home/andy` and a root-prefix replacement cannot reach it.

### Fail-fast

Each of these makes a path failure visible, apart from the `--out` option, which protects the
formal report during verification.

*   **`iq1m_paths.py`** raises at import if `ROOT` or `DATA` is not an existing directory, or if
    `configs/paths.env` is missing or malformed. The message names the path and its source.
    This reaches all 72 importers without touching them. `augment/modal_cosmos.py` runs
    remotely and does not import this module. Two consequences are accepted: an Explore run
    must `mkdir` its `IQ1M_DATA` first, and code importing this module will not run in a cloud
    session with no data. Cloud sessions only read and plan today.
*   **`scripts/lib/paths.sh`** exits if the root is missing, or if `IQ1M_DATA` is set to a
    missing directory, and exits if `cd "$REPO"` fails. It sets no shell options. It also defines
    `require_dir`, which the drivers call after choosing their default data root, so a missing
    `data_s4` stops a driver even without `set -e`.
*   **`protocol_v3_report.py`**: `load()` raises when a path is a symlink whose target is missing,
    and still returns `None` when the file was never computed, since cells can legitimately be
    empty. `singles()` uses `os.path.lexists`. A new `--out` option lets a rerun avoid overwriting
    the formal report.
*   **`configs/fusion/default.yaml`**: `cache: null`, like the other 47 configs that have the key.
    No queue job uses this file, but it is the default of `fusion/train.py --config`.

### Job queue

All 310 jobs in `data_s4/queue/jobs.jsonl` get a plain replacement of the old root with the new
one. State files are keyed by job id, which does not change, so done jobs stay done. Of the 10
job ids not done, 5 failed and 5 are blocked behind them. They stay that way, and the runner is
not started.

Generators (`scripts/sweep_jobs.py` and the four that import from it) get interpreters from
`env_python()`. Their `ROOT` is `SWEEP_DATA`, a different meaning from `iq1m_paths.ROOT`.

The queue runner starts only from the main checkout, because the queue is shared:
`scripts/job_queue.py:131` runs each job in the runner's own checkout, so a worktree runner would
run all pending shared jobs on branch code.

The other queue files with the old root (`data_s4/queue/{t5class.sh,t5class_pr.sh,lost_v1t.py,
salvage_boxes.py,radar_t_first.py,radar_t_rest.py,make_subset_root.py}`) and
`data/grade/download.sh` get the same replacement. No job references them; they are finished
one-off scripts, and `make_subset_root.py` there is a copy kept for provenance. Logs
(`data_s4/logs/`, `data/logs/`) are not changed.

### Migration script and order

`scripts/migrate_root.py` takes `--old`, `--new` and `--manifest-dir`, with the subcommands `plan`,
`apply` and `verify`. The manifest directory is
`/home/nas/Personal/Andy/migrations/2026-11-03-berlin-to-andy/`.

```text
plan     prints one count per row of the expected counts below; writes nothing
apply    refuses if a queue runner or a driver is running
         records queue counts, computed with job_queue.load_jobs() and state()
         then, for each item: copy backup, append manifest line, make the change
           1. symlinks            all dead today, so this cannot make anything worse
           2. .pth, egg-link, finders, direct_url
           3. shebangs and activate
           4. Python 3.10.22 and the openbox interpreter links
           5. queue files, last, so a failure above leaves the queue untouched
verify   imports, links, old root gone from migrated files, queue counts unchanged
```

| Expected count | Items |
|---|---|
| Symlinks | 295 |
| `bin/` text files | 200 (`cfar` 14, `depth` 26, `grt` 48, `modal` 13, `openbox` 31, `openbox_mmdet` 28, `pcdet` 40) |
| `site-packages` files | 11 |
| `pyvenv.cfg` and `bin/python` | 2 each |
| Queue and other text files | 9 |

The session compares `plan`'s output with this table before `apply`. A mismatch stops the work
and goes to Po-Lin.

`manifest.jsonl` is append-only and is never truncated. A rerun skips finished items and appends
only new ones. Text edits write a temporary file, copy the mode, then rename it, so a script
keeps its execute bit. If `verify` fails, the work stops, the state stays as it is, and the failure
is reported. No rebuild happens without Po-Lin's OK.

**Recovery.** A bad `apply` is recovered by fixing the script and rerunning, or by restoring one
file from its backup. There is no rollback command, because every link it would restore is dead
today and the environment files it would restore are broken.

**Timing.** The changes outside git go in before the PR merges, because the PR's verification
needs them. In that window, `master`'s code still names the old root. Its environments and links
get repaired, but its hard-coded paths and missing fail-fast remain until the merge.

### What research branches will need

Not done here. `research/det3d-occupancy` has 40 files with the old root and
`research/grade-bench` has 27; both must adopt `iq1m_paths` and `scripts/lib/paths.sh` when they
merge `master`. `GRT/nrdk` is empty in both worktrees, so `REPO/GRT/nrdk/grt` does not resolve there.
Both show mode-only changes (3277 files in `det3d`), so they need `core.fileMode=false`.

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| A partly populated wrong root passes the existence check, and `fusion/train.py:156-159` then prints the missing scenarios and the table shrinks | **Unmitigated.** No generic check can catch it. A correct `configs/paths.env` avoids it |
| A driver without `set -e` continues after a failed step, including a broken interpreter, and can print a milestone | Known issue, left for the follow-up. Review showed a blanket `set -e` adds new hangs (`run_g1r_v1.sh:26` stops before `G1R V1 ALL DONE`, and three drivers wait on that line) and cannot be tested on drivers that take many GPU-hours |
| The report differs from the 2026-10-21 version for reasons unrelated to the rename: 24 result JSON files under `results/fusion` and `results/det3d` are newer | Each changed value or new row must be traced to one of those files. Anything else is reported as unexplained |
| Python 3.10.22 differs from the unknown patch release the `openbox` environments were built on | Patch releases share an ABI. The import checks test this. No `openbox` reproduction run is planned |
| `uv run` or `uv sync` re-points the shared `nrdk` | Command removed from `CLAUDE.md`, with a warning. `verify` checks the `.pth` |
| Old code recreates the old root through `mkdir -p` (`eval/run_grt_eval.sh:12,16`) and writes results there | `verify` confirms the old root is absent. Other sessions must not run old drivers from before this PR |
| A `jobs.jsonl` rewrite races `job_queue.py add` | `apply` refuses to start while a runner or driver is running, and replaces the file atomically. Only Eng runs it |

**Security.** `CAPSTONE_ROOT` chooses which interpreters run, so it is trusted input. Nothing new is
exposed, because the root and environments are already world-writable on this NAS (mode 777).
`configs/paths.env` is sourced by shell, so it holds one plain `KEY=VALUE` line. No credentials are
read or moved, and backups hold only link targets and environment or queue text files.

**Scalability.** Not applicable: this is a one-off on a fixed set of files.

## Alternatives Considered

Po-Lin reviewed these on 2026-11-03 and 2026-11-04.

### Alternative A: Plain text replacement of Berlin with Andy

*   **Mechanism**: `sed` the old root everywhere.
*   **Pros**: The fastest option. Small, mechanical diff.
*   **Cons**: Leaves drivers pinned to the main checkout, so a worktree still runs the main
    checkout's code. Leaves the silent failures in place. Cannot repair the `/home/andy`
    interpreters.
*   **Reason for Rejection**: Rejected by author: it fixes only the first of the three failures.

### Alternative B: Find the root by walking up from the repo

*   **Mechanism**: Look in parent directories of the code for a marker file or a `data/` folder.
*   **Pros**: No tracked absolute path at all.
*   **Cons**: Assumes a worktree sits next to the data. A worktree elsewhere would find nothing,
    or find the wrong tree.
*   **Reason for Rejection**: Rejected by author: it ties code location to data location, and those
    are the two things this design keeps separate.

### Alternative C: Set the root only through an environment variable

*   **Mechanism**: `CAPSTONE_ROOT` in the shell profile, with no tracked default.
*   **Pros**: No absolute path in the repo.
*   **Cons**: Non-interactive shells, tmux sessions started by other tools, and the queue runner may
    not read the profile. The home directory was also just lost once.
*   **Reason for Rejection**: Rejected by author: long jobs must run detached (rule 9), which is where
    a profile is least dependable. The variable stays available as an override.

### Alternative D: A stable path, alone or with the repo changes

*   **Mechanism, neutral path**: A new fixed symlink that always points at the current root.
*   **Mechanism, `Berlin` link**: Recreate `/home/nas/Personal/Berlin` as a symlink to `Andy`, and
    still make the repo changes.
*   **Pros**: The `Berlin` link is the option that shrinks the work most. Only the `/home/andy`
    interpreters would need repair, `scripts/migrate_root.py` could go, and research branches would
    resolve their old paths without edits. The neutral path helps only later renames.
*   **Cons**: The neutral path still rewrites everything once, so it saves nothing now. The `Berlin`
    link leaves 295 links, about 200 environment files and 310 queue lines depending on a name that
    was deliberately removed, in a folder shared with other people.
*   **Reason for Rejection**: Rejected by author: the old name is meant to go.

### Alternative E: Keep links absolute and rewrite them to the new root

*   **Pros**: Smallest change to each link. Absolute links keep working if a link itself is moved.
*   **Cons**: A later rename must rewrite all of them again.
*   **Reason for Rejection**: Rejected by author: all these links stay inside one root that moves as a
    unit, and that is the case relative links handle.

### Alternative F: Give each worktree its own editable nrdk

*   **Mechanism**: A separate environment per worktree, or a wrapper setting `PYTHONPATH` everywhere.
*   **Pros**: A worktree would test exactly its own `nrdk`.
*   **Cons**: A 7.4 GB environment per worktree, or a wrapper for a case `CLAUDE.md` forbids.
*   **Reason for Rejection**: Rejected by author: the cost pays for changing the nrdk pin, which
    `CLAUDE.md` says not to do.

### Alternative G: Rebuild every environment

*   **Pros**: No stale text anywhere, and it would refresh `envs/video`.
*   **Cons**: `grt` must match `GRT/nrdk/grt/uv.lock`, while `openbox_mmdet` needs torch 2.1 with cu121
    wheels and `mmcv==2.1.0` from an OpenMMLab index. A rebuild could change package versions and so
    change results. It also means reinstalling about 35 GB of environments.
*   **Reason for Rejection**: Rejected by author: a repair leaves installed packages as they are, apart
    from the new interpreter in the two `openbox` environments.

### Alternative H: Warn rather than fail when the root is missing

*   **Pros**: Cannot break any existing flow, including cloud sessions importing code to read it.
*   **Cons**: Warnings in long detached logs go unread, and the target failure is a run that appears to
    finish.
*   **Reason for Rejection**: Rejected by author: a warning would not stop a report with cells missing.

### Alternative I: Also change `available_scenarios` to fail on missing caches

*   **Pros**: Closes a remaining way for a table to shrink. A typo in one cache variant name still skips
    a scenario after this design.
*   **Cons**: "Not built yet" is a legitimate state that training and the camera fallback rely on.
*   **Reason for Rejection**: Rejected by author: this changes experiment behaviour, not paths.

### Alternative J: `set -euo pipefail` in `paths.sh`

*   **Mechanism**: Every driver stops at its first error, through the shared preamble.
*   **Pros**: Would close most false milestones in one line.
*   **Cons**: `run_g1r_v1.sh:21-27` and `run_openbox_assign.sh:12-15` catch failures and still print their
    done lines, so the guarantee does not hold. `run_g1r_v1.sh:26` becomes fatal, and three drivers wait
    forever on the line it suppresses. Most of these drivers cannot be rerun here to test it.
*   **Reason for Rejection**: Rejected by author after review: a root check and a guarded `cd` meet the
    path goal. Driver strictness needs its own per-driver work.

### Alternative K: `$CAPSTONE_ROOT` in `jobs.jsonl`

*   **Mechanism**: Jobs hold the variable, and `job_queue.py` exports it.
*   **Pros**: Jobs do not name the root.
*   **Cons**: Under a runner from before this PR, commands expand to `/envs/...`, and the job gets a durable
    `.failed` state (`job_queue.py:111-114`). Generators also emit absolute `{ROOT}` paths, so the file
    holds two forms.
*   **Reason for Rejection**: Rejected by author after review: it adds a failure and removes nothing.

### Alternative L: A `rollback` subcommand

*   **Mechanism**: Restore every link and file from the manifest, with hash checks.
*   **Pros**: One command undoes the migration.
*   **Cons**: It restores dead links and broken environment files, and it would never run on the real tree.
    It needs conflict rules and tests of its own.
*   **Reason for Rejection**: Rejected by author after review: the manifest and backups allow any change to
    be undone by hand.

## Future Improvements

*   **Driver strictness**: decide per driver how a failed step ends the chain, including `run_lidar_u.sh`'s
    `| grep -v` inside `sh -c`, `run_g1r_v1.sh`, `run_openbox_assign.sh` and the `until grep` waits. This is
    a separate small PR.
*   **Scenario skips**: `available_scenarios` could report skipped scenarios more visibly, or a run could
    declare which scenarios it requires.
*   **`rclone` and Modal**: restore them when a download or Cosmos run is next needed. This needs Po-Lin's
    credentials.
*   **`envs/video`**: rebuild with `envs/mm/bin/micromamba` when the video tool is next used.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Compute and storage (rule 7, ask before more than about 1 GPU-hour or 100 GB)**: the end-to-end run uses
    one GPU for about 10 minutes: 10,907 frames of `outdoor/fifth` after stride 4, from the measured 12 minutes
    for a full trace, plus scoring. `envs/_python` is one Python download. No data is copied.
*   **Long jobs (rule 9)**: `migrate_root.py apply` and the end-to-end run each go in a named tmux session with a
    log under `/home/nas/Personal/Andy/migrations/2026-11-03-berlin-to-andy/`.
*   **Rule 11 (non-commercial code stays out of the Oshkosh deliverable)**: `augment/lidar_fog_hahner.py` keeps its
    first-line header. It gains an import of `iq1m_paths`; the reverse import does not exist, so no new file comes
    under that rule.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### Work order

Each commit has a pass condition, and later ones build on earlier ones.

1.  **Foundations:** items 1-3, 28. Pass: `tests/test_paths.py`.
2.  **Python and config:** items 4-17, 31, 32. Pass: `tests/test_no_absolute_root.py` for the code folders
    and `tests/test_report_links.py`.
3.  **Drivers:** items 18-25. Pass: `bash -n` on all of them, and the source-order and heredoc checks.
4.  **Migration and smoke scripts:** items 26, 27, 29. Pass: `tests/test_migrate_root.py`.
5.  **Docs:** items 33-37.
6.  **`/code-review`** on the diff. Each finding is fixed, or declined with a reason in the PR. Commit.
7.  **`plan`, then `apply`, then `verify`.** Design approval authorizes `apply`, provided the counts match the
    expected counts table. If they do not, stop and ask Po-Lin.
8.  **The Verification Plan** below. Any code change after this point reruns the tests and the smoke run.
9.  Push and open the PR to `master`. Then stop.

### Target Files to Create/Modify

#### Foundations

##### 1. `configs/paths.env` (Create)

*   **Proposed Changes**: One unquoted line, `CAPSTONE_ROOT=/home/nas/Personal/Andy`.

##### 2. `iq1m_paths.py` (Modify)

*   **Proposed Changes**: Read `CAPSTONE_ROOT` from the environment, else from `configs/paths.env`. Expose `ROOT`,
    `ENVS`, `THIRD_PARTY`, `FULL_DATA`, `SWEEP_DATA`, `env_python(name) -> Path`. `DATA`, `CACHE` and `STRIDE` keep
    their meaning. Raise `FileNotFoundError` at import if `ROOT` or `DATA` is not a directory, or if `paths.env` is
    missing or malformed, naming the path and whether it came from the environment or the file. Update the
    docstring, including `source configs/paths.env` for shell use.

##### 3. `scripts/lib/paths.sh` (Create)

*   **Proposed Changes**: Set `REPO` from `BASH_SOURCE`. Read `configs/paths.env` unless `CAPSTONE_ROOT` is set. Export
    `CAPSTONE_ROOT`. Define `require_dir <path>`, which exits 1 with a message if the path is not a directory. Call it
    on the root, and on `IQ1M_DATA` if set. `cd "$REPO" || exit 1`. Set no shell options.

#### Python with runtime paths

Each file replaces a hard-coded path with an `iq1m_paths` name. A file with no `sys.path` line gains the repo's usual
`sys.path.insert(0, str(REPO))`, since a script's own folder is what Python puts on the path.

##### 4. `augment/cosmos_depth_control.py` (Modify)

*   **Proposed Changes**: `FFMPEG` becomes a path under `ENVS / "cfar"`. Adds the `sys.path` line.

##### 5. `augment/lidar_fog_hahner.py` (Modify)

*   **Proposed Changes**: `HAHNER` uses `THIRD_PARTY`; `TABLES` uses `FULL_DATA`. Adds the `sys.path` line if the module
    is run as a script (`scripts/paper_jobs.py:63`). Docstring updated. Rule 11 header stays on line 1.

##### 6. `bev/lidar_ground_height.py` (Modify)

*   **Proposed Changes**: `D` uses `FULL_DATA`. Adds the `sys.path` line.

##### 7. `calib/self_calibrate.py` (Modify)

*   **Proposed Changes**: `FULL` uses `FULL_DATA`.

##### 8. `detect/openbox_pilot.py` (Modify)

*   **Proposed Changes**: `OPENBOX` and `MMDET_CFG` use `THIRD_PARTY`. The `iq1m_paths` import moves above line 24, where
    `OPENBOX` is first used.

##### 9. `detect/run_lidar_detector.py` (Modify)

*   **Proposed Changes**: `PCDET_TOOLS` uses `THIRD_PARTY`, after the existing `sys.path` line. Usage text updated.

##### 10. `realworld/ingest.py` (Modify)

*   **Proposed Changes**: `RAW`, `ROOT` and `PY` come from `FULL_DATA`, `SWEEP_DATA` and `env_python("grt")`. Adds the
    `sys.path` line. Docstring updated.

##### 11. `scripts/cosmos_q3_summary.py` (Modify)

*   **Proposed Changes**: `B` becomes `iq1m_paths.ROOT`. Adds the `sys.path` line.

##### 12. `scripts/make_subset_root.py` (Modify)

*   **Proposed Changes**: `FULL`, the `--root` default and the docstring on line 3 use `iq1m_paths`. Links get a relative
    target. Adds the `sys.path` line.

##### 13. `scripts/sweep_jobs.py` (Modify)

*   **Proposed Changes**: `ROOT = SWEEP_DATA`. `GRT`, `DEPTH` and `PCDET` come from `env_python()`. Adds the `sys.path`
    line. `avail_jobs.py`, `stage2_jobs.py`, `stage3_jobs.py` and `paper_jobs.py` import these and need no change.

##### 14. `scripts/job_queue.py` (Modify)

*   **Proposed Changes**: Usage text only: `$CAPSTONE_ROOT/data_s4`, and a line saying the runner starts only from the
    main checkout.

##### 15. `scripts/protocol_v3_report.py` (Modify)

*   **Proposed Changes**: `load()` raises on a dangling link and still returns `None` for a file never computed.
    `singles()` tests with `os.path.lexists` and creates relative links. `report` gains `--out <dir>`, default unchanged.

#### Config

##### 16. `configs/fusion/default.yaml` (Modify)

*   **Proposed Changes**: `cache: null`. The header comment says the cache root comes from `IQ1M_DATA`.

##### 17. `configs/fusion/folds_realworld.yaml` (Modify)

*   **Proposed Changes**: Comments only: `$CAPSTONE_ROOT/data_s4`.

#### Shell drivers

##### 18. The 16 pinned drivers (Modify)

`scripts/run_c_fifth.sh`, `run_cosmos_q3.sh`, `run_dstar.sh`, `run_dstar2.sh`, `run_dstar2_pick.sh`, `run_dstar3.sh`,
`run_fill_clean.sh`, `run_g1r_v1.sh`, `run_heads_v3.sh`, `run_l2u_after_export.sh`, `run_lidar_u.sh`,
`run_openbox_assign.sh`, `run_openbox_trace.sh`, `run_raa_v3.sh`, `run_t2_scale.sh`, `run_t2lu_scale.sh`

*   **Proposed Changes**:
    *   The first command after the header comment is `source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"`, replacing
        the `cd`. This matters in `run_openbox_assign.sh`, which exports before its `cd` today.
    *   The 15 that set a data root use `export IQ1M_DATA=${IQ1M_DATA:-$CAPSTONE_ROOT/data_s4}`, followed by
        `require_dir "$IQ1M_DATA"`.
    *   Other old-root literals become `$CAPSTONE_ROOT`, except inside a quoted heredoc, where the variable would not
        expand. `run_dstar3.sh:35` uses `from iq1m_paths import DATA`, the root its own fusion step writes under.
    *   `run_cosmos_q3.sh:17` becomes `T=${T:-$CAPSTONE_ROOT/data/cosmos/trial_hr}`, and its `ln -s` target is relative.
    *   No `set` options change.

##### 19. `eval/run_grt_eval.sh` (Modify)

*   **Proposed Changes**: Sources `"$(dirname "${BASH_SOURCE[0]}")/../scripts/lib/paths.sh"`. `ROOT` becomes
    `$CAPSTONE_ROOT`. `REPO` comes from the library.

##### 20. `scripts/gpu_pick.sh` (Modify)

*   **Proposed Changes**: `R` uses `$CAPSTONE_ROOT/data_s4`, since picks are shared across chains. It is sourced after
    `paths.sh`, so the variable is set.

##### 21. `scripts/mark_done.sh` (Modify)

*   **Proposed Changes**: Sources `paths.sh`. Default `R` uses `$CAPSTONE_ROOT`.

##### 22. `scripts/memwatch.sh` (Modify)

*   **Proposed Changes**: Sources `paths.sh`, then `cd "$CAPSTONE_ROOT/data_s4"`.

##### 23. `scripts/setup_pcdet_env.sh` (Modify)

*   **Proposed Changes**: Sources `paths.sh`. `B` becomes `$CAPSTONE_ROOT`. `UV` becomes `uv` from `PATH`.

##### 24. `scripts/download_iq1m_all.sh` (Modify)

*   **Proposed Changes**: Sources `paths.sh`. `LOCAL` and `LOG_DIR` use `$CAPSTONE_ROOT`. `RCLONE` comes from `PATH`. The
    `ln -sfn` at line 26 gets the relative target `../_camera/video.avi`. It fails with `command not found` until `rclone` is
    restored.

##### 25. `scripts/download_iq1m_bike_test.sh`, `scripts/download_iq1m_outdoor_test.sh` (Modify)

*   **Proposed Changes**: Same changes as item 24, at `download_iq1m_bike_test.sh:25` and `download_iq1m_outdoor_test.sh:31`.

#### New scripts

##### 26. `scripts/migrate_root.py` (Create)

*   **Type / Scope**: Python CLI, stdlib only.
*   **Proposed Changes**:

    ```text
    migrate_root.py plan|apply|verify --old PATH --new PATH --manifest-dir DIR
                    [--skip-python] [--skip-imports]

    manifest.jsonl, append-only, one object per change:
      {"kind": "symlink", "path": ..., "before": <target>, "after": <target>}
      {"kind": "text", "path": ..., "sha_before": ..., "sha_after": ..., "backup": ...}
      {"kind": "python_link", "path": ..., "before": <target>, "after": <target>}
    ```

    Targets come from fixed rules rather than a tree-wide replacement, so the rules do not select provenance JSON:

    *   Symlinks with a target under `--old`, found under `data/`, `data_s4/` and `MSCV-Capstone/data`.
        `MSCV-Capstone/video/` is not scanned.
    *   For `grt`, `pcdet`, `cfar`, `depth`, `modal`, `openbox`, `openbox_mmdet`: text files in `bin/`, and in
        `site-packages` only `*.pth`, `*.egg-link`, `__editable___*_finder.py` and `*.dist-info/direct_url.json`. A file
        with a NUL byte is skipped and reported. Symlinks in `bin/` are not followed.
    *   For `openbox` and `openbox_mmdet` only, unless `--skip-python`: install Python as in the Technical Plan; point
        `bin/python` at `../../_python/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10`, checking that it resolves; replace
        the `home` line in `pyvenv.cfg`.
    *   `data_s4/queue/jobs.jsonl`, the 7 other queue scripts and `data/grade/download.sh`: old root becomes new root.
    *   Preflight in `apply`: `pgrep -f` for `job_queue.py` and `scripts/run_`; refuse if either matches.
    *   `verify`, unless `--skip-imports`: runs the import checks in the Verification Plan. Always: fails on a dangling link
        it migrated, lists other dangling links, confirms `--old` does not exist, confirms it is gone from the migrated
        files, recomputes queue counts and compares them with the counts `apply` recorded, and confirms `grt`'s `.pth`
        still names the main checkout.

##### 27. `scripts/smoke_paths.sh` (Create)

*   **Type / Scope**: Shell driver, end-to-end check. Takes a GPU index.
*   **Proposed Changes**:
    1.  `set -euo pipefail`, then source `paths.sh`. Refuse tracked changes (`git status --porcelain --untracked-files=no`).
    2.  Print `REPO`, `HEAD` and `nrdk.__file__`.
    3.  Build the smoke root `$CAPSTONE_ROOT/migrations/smoke/<short commit>`, with relative links to `iq1m`,
        `iq1m-checkpoints` and `data_s4/cache/lidar_bev/clean`. Keying by commit means a rerun on new code cannot reuse an
        old cache.
    4.  With `IQ1M_DATA=<smoke root> IQ1M_STRIDE=4 JAXTYPING_DISABLE=1 CUDA_VISIBLE_DEVICES=<gpu>`, run
        `bev/grt_to_bev.py --variant clean --traces outdoor/fifth`, then
        `eval/chamfer_eval.py --name smoke --pred bev:<smoke root>/cache/radar_bev/clean --az-min -55.9 --az-max 56.3
        --traces outdoor/fifth`. These limits are `configs/fov.yaml`'s, the baseline's mask; ±56 selects different columns.
    5.  Compare with `data_s4/results/chamfer/R_clean_fov56/outdoor/fifth/metrics.npz`: identical `ts`, 10,907 frames, and
        `abs(a-b).mean() <= 1e-4 * b.mean()` on `chamfer_m`. 0.01% is a chosen limit; for context, R agreed with the authors'
        files to 0.008% on 2026-09-24.
    6.  Check that `commit` in `cache/radar_bev/clean/outdoor/fifth/meta.json` equals `git rev-parse --short HEAD`. Exit
        non-zero on any failure.

#### Tests

There is no test folder today. These use stdlib `unittest`. Run from a checkout:
`/home/nas/Personal/Andy/envs/grt/bin/python -m unittest discover tests`.

##### 28. `tests/test_paths.py` (Create)

*   **Proposed Changes**: Using subprocesses and temporary directories: the default root comes from `paths.env`; `CAPSTONE_ROOT`
    and `IQ1M_DATA` override it; a missing `ROOT` or `DATA` raises and names the path; a missing or malformed `paths.env` raises;
    Python and shell resolve the same root; `paths.sh` exits non-zero on a missing root and on a missing set `IQ1M_DATA`; `paths.sh`
    sets no shell options; a driver stub started from another directory ends up in its own repo root, including from a temporary
    copy.

##### 29. `tests/test_migrate_root.py` (Create)

*   **Proposed Changes**: On a temporary tree with the old root's shape, using `--skip-python` and `--skip-imports`: `plan` changes
    nothing and leaves the manifest unchanged; `apply` produces relative links that resolve to the right files; `.pth`, shebangs and a
    finder file are rewritten; the execute bit is kept; a provenance `meta.json` is unchanged; `jobs.jsonl` gets the new root; a second
    `apply` does nothing; `plan` after `apply` shows nothing left and leaves the manifest unchanged; an `apply` interrupted between entry
    and change completes on rerun; a `pyvenv.cfg` `home` under another prefix is replaced; a NUL-byte file is skipped; `video/` is not
    scanned; a link that would not resolve is refused; `apply` refuses when the preflight match is stubbed in.

##### 30. `tests/test_no_absolute_root.py` (Create)

*   **Proposed Changes**:
    *   `git grep --untracked -I -E '/home/'` over `*.py *.sh *.yaml` in `augment bev calib camnet configs detect eval fusion realworld
        scripts iq1m_paths.py` has no hits. `configs/paths.env` is not matched by those globs, and Spring folders are not scanned, which
        leaves `/home/nas/polin` paths out. On 2026-11-04 the only hits are the old root.
    *   No driver has a `cd` to an absolute repo path.
    *   In each driver, no `$CAPSTONE_ROOT` appears above the `source` line, and none appears inside a quoted heredoc.

##### 31. `tests/test_report_links.py` (Create)

*   **Proposed Changes**: With a temporary `IQ1M_DATA`: `load()` raises on a dangling `metrics.npz` link, returns `None` on a missing file,
    and returns data on a relative link. `singles()`'s link step treats an existing dangling link as present and creates new links as
    relative.

#### Usage text only

##### 32. Docstring updates (Modify)

`augment/cosmos_prep.py`, `bev/camera_depth.py`, `bev/cfar_to_bev.py`, `detect/vis_lidar_detector.py`, `eval/video.py`,
`scripts/bench_cache_read.py`

*   **Proposed Changes**: Example commands change to `$CAPSTONE_ROOT/...`.

#### Docs

##### 33. `CLAUDE.md` (Modify)

*   **Proposed Changes**:
    *   Lines 72, 78, 84, 114, 115, 117, 118: new paths.
    *   Line 46: starting a worktree session uses `cwd` at the worktree folder, per the new procedure.
    *   Line 58 and Layout: the current branch is `master`, and "Spring = `master`" no longer holds. Add `configs/paths.env`,
        `scripts/lib/`, `tests/`.
    *   Environment: `uv` at `/usr/local/bin/uv`. Line 86: `rclone` not installed. Add `envs/_python`.
    *   Lines 92-93: replace `uv run` with `cd GRT/nrdk/grt && /home/nas/Personal/Andy/envs/grt/bin/python evaluate.py --help`, and warn
        against `uv run` or `uv sync` on a shared environment.
    *   Common commands: `data/...` examples name the full path, since worktrees have no `data` link.
    *   A short Paths rule: never write an absolute root in code; use `iq1m_paths` or `scripts/lib/paths.sh`. The queue runner starts only
        from the main checkout.
    *   Operating model, Design review: EGM commands are typed by Po-Lin; sessions stop and tell him which one to type.
    *   Operating model, worktrees: the app refuses to create worktrees under `/home/nas`, so main creates each with `git worktree add` next
        to the main checkout, runs `git submodule update --init GRT/nrdk`, sets `core.fileMode=false` with `git config --worktree` (plus the
        submodule), and starts the session with `cwd` at that folder and `use_worktree: false`. Main removes the worktree after merge.
    *   Line 156 is a dated status entry and stays as history.

##### 34. `docs/cloud-handoff.md`, `docs/cosmos-server-runbook.md`, `realworld/capture_protocol.md` (Modify)

*   **Proposed Changes**: Live instructions: new paths, the `uv` location, and in `cloud-handoff.md` a note that `iq1m_paths` raises at import when
    there is no data.

##### 35. `docs/paper-implementation-plan.md` (Modify)

*   **Proposed Changes**: Lines 22, 28, 29 and 30 are instructions and change. Line 74 is a dated status entry and stays.

##### 36. `docs/plan.md` (Modify)

*   **Proposed Changes**: Line 346 (Layout) changes, plus a changelog line, per `CLAUDE.md:137`. Line 205 is a `[Resolved 2026-09-23]` record and
    stays. Notion is outside this lane, so the PR notes that main should check whether the Notion page has that line.

##### 37. `docs/designs/path-migration.md` (Create)

*   **Proposed Changes**: This document.

#### Kept as they are, with the old root

`docs/experiments.md` and `docs/council/council-report-20261013-185222Z-qdbc0bf43.html` are historical records. So are `CLAUDE.md:156`,
`docs/plan.md:205` and `docs/paper-implementation-plan.md:74`. This design document has to name the old path. The PR body lists these as G1's
justified remainder.

### Changes outside git

Made by `migrate_root.py`, not in the PR:

*   295 symbolic links under `data/`, `data_s4/` and `MSCV-Capstone/data`.
*   Environment files as listed in the Technical Plan.
*   `envs/_python/` (new).
*   `data_s4/queue/jobs.jsonl`, 7 queue scripts, `data/grade/download.sh`.
*   `migrations/2026-11-03-berlin-to-andy/` (new).

Made by `scripts/smoke_paths.sh`: `migrations/smoke/<short commit>/` (new), not in the manifest.

### Verification Plan

Each check is reported in the PR with its output. A failed or skipped check is listed as failed or skipped.

*   **Unit tests**: `/home/nas/Personal/Andy/envs/grt/bin/python -m unittest discover tests`, all passing.
*   **G1**: `git grep -I /home/nas/Personal/Berlin` output pasted, each line justified.
*   **G2**: `tests/test_no_absolute_root.py`.
*   **G3**: `scripts/smoke_paths.sh` from this worktree, on a committed tree. It is the only driver run. The other drivers get `bash -n` and the
    source-order check, and the PR says so.
*   **G4**: `migrate_root.py verify` imports each with its modules:
    *   `grt`: `nrdk`, `roverd`, `xwr`, `torch` with 4 GPUs visible
    *   `pcdet`: `torch`, `spconv`, `pcdet`, `pcdet.ops.iou3d_nms.iou3d_nms_cuda`, `roverd`, `ouster.sdk`, as in `scripts/setup_pcdet_env.sh:45-50`
    *   `cfar`: `xwr`, `imageio_ffmpeg`
    *   `depth`: `transformers`, `torch`
    *   `modal`: `modal`
    *   `openbox`: `torch`, `sam2`
    *   `openbox_mmdet`: `torch`, `mmcv`, `mmcv.ops.nms`, `mmdet`, `sam2`

    `python` after `activate` is checked to be the environment's interpreter.
*   **G5, report**: copy `data_s4/results/sweep/protocol_v3_report.md` aside first. Then run
    `IQ1M_DATA=/home/nas/Personal/Andy/data_s4 <grt python> scripts/protocol_v3_report.py report --out <temp>`. Pass: every row present, and no cell
    changes from a number to `—` or `not finished`. A changed number or a new row or cell must be traced to a result file newer than 2026-10-21 and
    listed in the PR. Anything else is reported as unexplained. The formal report is not overwritten.
*   **G5, fail-fast**: `IQ1M_DATA=/nonexistent` with `eval/chamfer_eval.py --help`, and `CAPSTONE_ROOT=/nonexistent` with `scripts/mark_done.sh`. Each
    must exit non-zero and name the path. `tests/test_report_links.py` covers the dangling link.
*   **G6**: `scripts/smoke_paths.sh`, as specified in item 27. A failure stops the work and is reported.
*   **G7**: `tests/test_migrate_root.py`, plus a `plan` run after `apply` showing nothing left to do.
*   **G8**: `CLAUDE.md` read against item 33, and a `grep` for `~/.local/bin/uv`, `uv run` and `degradation-sweep` outside dated entries.
*   **Queue**: `verify` compares the counts `apply` recorded with fresh ones. `job_queue.py status` is not used, because it only prints a stale `STATUS.md`.
*   **Code review**: `/code-review` before `apply`. Each finding fixed, or declined with a reason in the PR.

--------------------------------------------------------------------------------

*Drafted with EGM*
