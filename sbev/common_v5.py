"""Protocol v5 (docs/designs/v5-detection-first.md, configs/v5_detection.yaml): columns, store root, code hashes and the cache layout, with no torch import.

v5 is a new protocol beside v4 and edits no v4 file. Its names live here, never in sbev.common (COLUMNS there is iterated by sbev/report.py and sbev/train.py).

Store. $V5_ROOT (default $IQ1M_DATA/scoreboard_v5; never V4_ROOT, never set globally: the v4 tmux sessions inherit shell variables). Its cache/ holds
  - read-only links into scoreboard_v4/cache for what v5 does not change: frames/<every variant> (camera images), radar_bev/smoke_s*, cfar_meta/{clean, smoke_s*},
    ra/{clean, smoke_s*} and rows (the row lists); clean GRT stays the formal $IQ1M_DATA/cache/radar_bev/clean (as v4 reads it);
  - real folders for the rows v5 rebuilds under configs/degradation_v5.yaml (section 5.1): radar_bev, cfar_meta and ra for rain_s*, snow_s*, mud_s*;
  - grt5/<variant>/<trace>: the GRT-5 maps (sbev/grt5.py).
`link_v4()` makes the links; `writable()` refuses a path that resolves into scoreboard_v4.
"""
import hashlib
import json
import os
from pathlib import Path

from iq1m_paths import DATA

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/v5_detection.yaml"
DEGRADATION_V5 = REPO / "configs/degradation_v5.yaml"

FOLDS = ("fifth", "central", "ptbreeze")
# v5 columns (section 3.3): column -> (label, radar input kind). Kinds: none, cfar (meta, 5 sweeps), cfar1 (meta, 1 sweep), grt (GRT probability, 1 frame),
# grt5 (GRT-5: 5 frames at 20 Hz, mean of logits, sigmoid, uint8), ra (range-azimuth magnitude)
COLUMNS_V5 = {"c": ("C", "none"), "cr_cfar": ("C+R-CFAR (5 sweeps)", "cfar"), "cr_grt": ("C+R-GRT (1 frame)", "grt"),
              "cr_cfar_1": ("C+R-CFAR-1 (1 sweep, equal-frame control)", "cfar1"), "cr_grt_5": ("C+R-GRT-5 (5 frames at 20 Hz, equal-frame control)", "grt5"),
              "cr_ra": ("C+R-RA (range-azimuth FFT magnitude)", "ra")}
RADAR_ONLY_HEADS_V5 = ("r_grt", "r_cfar_5", "r_cfar_1", "r_cfar_occ", "r_grt_5_mean", "r_grt_5_max", "r_ra")   # section 7
NC_DERIVED_V5 = set(COLUMNS_V5)          # every Simple-BEV column starts from the nuScenes camera encoder (rule 11 by analogy)

from sbev.common import CONDITIONS, ROWS21  # noqa: E402,F401  (the same 21 rows as v4)
REBUILT = tuple(f"{c}_s{l}" for c in ("rain", "snow", "mud") for l in (1, 2, 3, 4))   # radar rows rebuilt under degradation_v5.yaml
LINKED_RADAR = tuple(f"smoke_s{l}" for l in (1, 2, 3, 4))                                # no cover or phase term: equal to v4's caches
RADAR_CACHES = ("radar_bev", "cfar_meta", "ra")
# radar-clean variants (section 5.2): each weather row with the clean radar; descriptive table, no pass / kill
RADAR_CLEAN_ROWS = [f"{c}_s{l}_rc" for c in ("rain", "snow", "smoke", "mud") for l in (1, 2, 3, 4)]

# every unchanged v4 file a v5 input or weight depends on (sbev.common.code_hashes' set) plus what the v5 code reads, and the v5 files.
# Planned files that do not exist yet would hash as "absent" (none left since the Phase 1 code of 2026-11-13; no v5 run had trained before it).
V4_DEPENDENCIES = ["sbev/model.py", "sbev/data.py", "sbev/forward.py", "sbev/radar_meta.py", "sbev/released_init.py", "sbev/train.py", "sbev/common.py",
                   "third_party/simple_bev/nets/segnet.py", "bev/cfar_to_bev.py", "bev/cfar_sweeps.py", "bev/ra_to_bev.py", "bev/grt_to_bev.py", "bev/radar_degraded.py",
                   "augment/radar_degrade.py", "configs/degradation.yaml", "configs/ra_freeze.yaml", "configs/det_protocol.yaml", "configs/v4_strata.yaml",
                   "eval/det_score.py", "detect/gt_candidates.py", "detect/run_lidar_detector.py"]
V5_FILES = ["sbev/common_v5.py", "sbev/targets_v5.py", "sbev/det_decode.py", "sbev/grt5.py", "sbev/gate_v5.py", "configs/degradation_v5.yaml", "configs/v5_detection.yaml",
            "sbev/model_v5.py", "sbev/released_init_v5.py", "sbev/loss_v5.py", "sbev/data_v5.py", "sbev/train_v5.py", "sbev/forward_v5.py",   # Phase 1 code: 2026-11-13
            "eval/v5_score.py", "detect/head_a3.py", "detect/bev_box_head.py"]                                                                                        # scorer, 2026-11-13
V5_PLANNED = []


def sb_root_v5() -> Path:
    """Protocol v5's store: $V5_ROOT, default $IQ1M_DATA/scoreboard_v5. Never a v4 or v3.x store."""
    root = Path(os.environ.get("V5_ROOT") or DATA / "scoreboard_v5")
    for formal in ("scoreboard", "scoreboard_v31", "scoreboard_v31_sbev", "scoreboard_v4"):
        if root.resolve() == (DATA / formal).resolve():
            raise SystemExit(f"{root} is not a v5 store")
    return root


def v4_root() -> Path:
    """scoreboard_v4 as v5 reads it (read only): $IQ1M_DATA/scoreboard_v4. V4_ROOT is deliberately not read."""
    return DATA / "scoreboard_v4"


def code_hashes_v5() -> dict:
    """sha256 of the v5 files and every unchanged v4 file they depend on (Simple-BEV utils included); 'absent' for a planned file not written yet."""
    files = sorted(set(V4_DEPENDENCIES + V5_FILES + V5_PLANNED)) + [str(p.relative_to(REPO)) for p in sorted(REPO.glob("third_party/simple_bev/utils/*.py"))]
    out = {}
    for f in files:
        p = REPO / f
        if not p.exists():
            if f not in V5_PLANNED:
                raise FileNotFoundError(p)
            out[f] = "absent"
        else:
            out[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# files that decide no input and no weight of a trained v5 network: forwards, decoding, scoring, the gate and this registry. A trained run records every hash
# (provenance) but its resume and forward check only weight_hashes_v5(), so a later fix to these files never strands a trained run.
NOT_WEIGHT_FILES = ("sbev/forward_v5.py", "sbev/forward.py", "sbev/gate_v5.py", "sbev/det_decode.py", "eval/det_score.py", "sbev/common_v5.py", "eval/v5_score.py",
                    "detect/head_a3.py", "detect/bev_box_head.py")     # the radar-only heads' code: recorded, but it decides no Simple-BEV weight


def weight_hashes_v5() -> dict:
    """code_hashes_v5() without NOT_WEIGHT_FILES: what a v5 run's resume and forward compare against what trained it."""
    return {k: v for k, v in code_hashes_v5().items() if k not in NOT_WEIGHT_FILES}


def fingerprint(hashes: dict) -> str:
    """12 hex digits of the sha256 of the sorted-key JSON of a hash dict (as main checks sbev.common.code_hashes())."""
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]


def config_sha256(path: Path = CONFIG) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def radar_kind_dir(cache: str, variant: str) -> Path:
    """Where v5 reads a radar cache variant: clean GRT from the formal cache, everything else under $V5_ROOT/cache (rebuilt folders or links)."""
    assert cache in RADAR_CACHES, cache
    if cache == "radar_bev" and variant == "clean":
        return DATA / "cache/radar_bev/clean"
    return sb_root_v5() / "cache" / cache / variant


def link_plan() -> list:
    """(link path under $V5_ROOT/cache, target in scoreboard_v4/cache) for everything v5 shares with v4. Rebuilt rows (REBUILT) are never linked."""
    v4c, v5c = v4_root() / "cache", sb_root_v5() / "cache"
    out = [(v5c / "rows", v4c / "rows")]
    out += [(v5c / "frames" / d.name, d) for d in sorted((v4c / "frames").iterdir()) if d.is_dir()]
    for cache in RADAR_CACHES:
        for v in (("clean",) if cache != "radar_bev" else ()) + LINKED_RADAR:
            out.append((v5c / cache / v, v4c / cache / v))
    for link, target in out:
        assert not (link.parent.name in RADAR_CACHES and link.name in REBUILT), link   # camera frames of every row are shared; rebuilt radar rows never
    return out


def link_v4() -> list:
    """Create the read-only links (idempotent); refuse an existing path that is not the expected link. -> [(link, target)]."""
    made = []
    for link, target in link_plan():
        if not target.exists():
            raise FileNotFoundError(target)
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise SystemExit(f"{link} points to {link.resolve()}, expected {target}")
            continue
        if link.exists():
            raise SystemExit(f"{link} exists and is not a link to {target}")
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, link)
        made.append((link, target))
    return made


def writable(path: Path) -> Path:
    """A v5 writer's output path: refuse anything that resolves into scoreboard_v4 (the links are read only)."""
    p = Path(path)
    probe = p
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if (probe.resolve() / p.relative_to(probe)).is_relative_to(v4_root().resolve()):
        raise SystemExit(f"{p} resolves into scoreboard_v4, which v5 never writes")
    return p


def write_plan() -> Path:
    """$V5_ROOT/plan.json: the v5 code hashes, their fingerprint, the v5 config sha256, the v4 fingerprint and the links."""
    from sbev.common import code_hashes
    root = sb_root_v5()
    root.mkdir(parents=True, exist_ok=True)
    h = code_hashes_v5()
    plan = {"protocol": "v5-detection-first", "config_sha256": config_sha256(), "degradation_v5_sha256": config_sha256(DEGRADATION_V5),
            "code_hashes_v5": h, "fingerprint_v5": fingerprint(h), "v4_fingerprint": fingerprint(code_hashes()), "rebuilt_rows": list(REBUILT),
            "links": {str(l.relative_to(root)): str(t) for l, t in link_plan()}}
    f = root / "plan.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, indent=1))
    os.replace(tmp, f)
    return f


DEV_TRACES = ("outdoor/fifth", "outdoor/shadyside.central", "bike/ptbreeze.back", "bike/ptbreeze.out")
DONE_FILE = {"radar_bev": "meta.json", "cfar_meta": "rows.npy", "ra": "rows.npy"}


def stamp(folder: Path) -> Path:
    """After a rebuilt cache of one trace is written: record that it was built under degradation_v5.yaml (refuses any other config)."""
    cfg = os.environ.get("IQ1M_DEGRADATION_CONFIG")
    if not cfg or config_sha256(Path(cfg)) != config_sha256(DEGRADATION_V5):
        raise SystemExit(f"{folder}: IQ1M_DEGRADATION_CONFIG={cfg!r} is not configs/degradation_v5.yaml")
    folder = writable(Path(folder))
    if not folder.is_dir():
        raise SystemExit(f"{folder} is missing")
    f = folder / "v5_degradation.json"
    f.write_text(json.dumps({"IQ1M_DEGRADATION_CONFIG": cfg, "sha256": config_sha256(DEGRADATION_V5)}, indent=1))
    return f


def check_rebuilt() -> list:
    """Every rebuilt (cache, row, trace) is finished, stamped with degradation_v5.yaml, and (GRT) its meta.json carries the v5 cover and phase. -> problems."""
    import yaml
    radar = yaml.safe_load(open(DEGRADATION_V5))["radar"]
    bad = []
    for cache in RADAR_CACHES:
        for v in REBUILT:
            for t in DEV_TRACES:
                d = sb_root_v5() / "cache" / cache / v / t
                if d.is_symlink() or any(p.is_symlink() for p in d.parents if p.is_relative_to(sb_root_v5())):
                    bad.append(f"{d}: a link")
                    continue
                if not (d / DONE_FILE[cache]).exists():
                    bad.append(f"{d}: not finished")
                    continue
                s = d / "v5_degradation.json"
                if not s.exists() or json.loads(s.read_text())["sha256"] != config_sha256(DEGRADATION_V5):
                    bad.append(f"{d}: no v5 stamp")
                if cache == "radar_bev":
                    cond, lvl = v.rsplit("_s", 1)
                    deg = json.loads((d / "meta.json").read_text())["degradation"]
                    want = (float(radar[cond]["cover_two_way_db"][int(lvl) - 1]), float(radar[cond]["phase_error_deg"][int(lvl) - 1]))
                    if (deg["cover_two_way_db"], deg["phase_error_deg"]) != want:
                        bad.append(f"{d}: meta.json cover / phase {deg['cover_two_way_db']} / {deg['phase_error_deg']}, v5 wants {want}")
    return bad


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="v5 store: links into scoreboard_v4, plan.json, cache stamps and checks")
    ap.add_argument("what", choices=["links", "plan", "fingerprint", "stamp", "check"])
    ap.add_argument("folder", nargs="?")
    a = ap.parse_args()
    if a.what == "stamp":
        print(stamp(Path(a.folder)))
        raise SystemExit(0)
    if a.what == "check":
        problems = check_rebuilt()
        print("\n".join(problems) or f"all {len(RADAR_CACHES) * len(REBUILT) * len(DEV_TRACES)} rebuilt caches finished and stamped")
        raise SystemExit(1 if problems else 0)
    if a.what == "links":
        for l, t in link_v4():
            print(f"{l} -> {t}")
        print(f"links ok under {sb_root_v5() / 'cache'}")
    elif a.what == "plan":
        print(write_plan())
    else:
        print(fingerprint(code_hashes_v5()))
