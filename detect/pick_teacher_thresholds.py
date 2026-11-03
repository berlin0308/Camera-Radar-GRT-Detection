"""Teacher v2 thresholds (P1.14 (1), pre-registered 10/08): re-chosen off the test trace.

Rule: per class the lowest score threshold in 0.3 0.4 0.5 0.6 0.7 whose persistence is >= 0.90 with >= 20 kept boxes
in the eval region (both measured inside the region); else keep the 9/29 value and flag it. Classes dropped on 9/29 stay
dropped. Reads the summary_t<thresh>.json files of detect/vis_lidar_detector.py --thresh <t>, writes
configs/det_teacher_v2.yaml (configs/det_teacher.yaml with the new thresholds and the evidence as comments).

  python detect/pick_teacher_thresholds.py --trace outdoor/shadyside.central --name voxelnext_nusc_dense
  python detect/pick_teacher_thresholds.py --selftest
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from iq1m_paths import DATA  # noqa: E402

GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
MIN_PERSIST, MIN_BOXES = 0.90, 20


def pick(summaries: dict, old: dict) -> dict:
    """summaries: thresh -> summary json; old: class -> 9/29 thresh. Returns class -> (thresh, flagged, evidence)."""
    out = {}
    for c, t_old in old.items():
        ev = {t: (summaries[t]["persistence_by_class_in_fov"].get(c), summaries[t]["class_counts_kept_in_fov"].get(c, 0))
              for t in GRID}
        ok = [t for t in GRID if ev[t][0] is not None and ev[t][0] >= MIN_PERSIST and ev[t][1] >= MIN_BOXES]
        out[c] = (ok[0], False, ev) if ok else (t_old, True, ev)
    return out


def selftest() -> None:
    s = {t: {"persistence_by_class_in_fov": {"car": 0.79 + t / 5, "bicycle": 0.99},
             "class_counts_kept_in_fov": {"car": 100, "bicycle": 5}} for t in GRID}
    r = pick(s, {"car": 0.5, "bicycle": 0.5, "truck": 0.5})
    assert r["car"][:2] == (0.6, False)       # 0.85 / 0.87 / 0.89 / 0.91 at 0.3 ... 0.6
    assert r["bicycle"][:2] == (0.5, True)    # persistent but < 20 boxes: keep 9/29, flag
    assert r["truck"][:2] == (0.5, True)      # never detected
    print("selftest ok")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trace", default="outdoor/shadyside.central")
    p.add_argument("--name", default="voxelnext_nusc_dense")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        return selftest()
    d = DATA / "figures/det" / args.name / args.trace
    summaries = {t: json.load(open(d / f"summary_t{t:g}.json")) for t in GRID}
    cfg = yaml.safe_load(open(REPO / "configs/det_teacher.yaml"))
    res = pick(summaries, {c: v["thresh"] for c, v in cfg["classes"].items()})
    lines = [f"# Teacher v2 (P1.14 (1), 10/08): thresholds re-chosen off the test trace by detect/pick_teacher_thresholds.py",
             f"# on {args.trace} ({args.name}, {summaries[GRID[0]]['frames']} frames, every frame). Rule (pre-registered):",
             f"# per class the lowest of {list(GRID)} with persistence >= {MIN_PERSIST} and >= {MIN_BOXES} kept boxes in the",
             "# eval region, both measured inside it; else the 9/29 value (configs/det_teacher.yaml), flagged.",
             "# Evidence per class: thresh -> (persistence in region, kept boxes in region)."]
    for c, (t, flag, ev) in res.items():
        cfg["classes"][c]["thresh"] = t
        e = ", ".join(f"{k:g}: ({'-' if v[0] is None else f'{v[0]:.2f}'}, {v[1]})" for k, v in ev.items())
        lines.append(f"#   {c}: {t:g}{'  FLAGGED (rule not met, 9/29 value kept)' if flag else ''}  [{e}]")
        print(lines[-1][4:])
    cfg["thresholds_source"] = f"{args.trace} {args.name} (teacher v2); 9/29 values were chosen on outdoor/fifth (test)"
    out = REPO / "configs/det_teacher_v2.yaml"
    out.write_text("\n".join(lines) + "\n" + yaml.safe_dump(cfg, sort_keys=False))
    print("->", out)


if __name__ == "__main__":
    main()
