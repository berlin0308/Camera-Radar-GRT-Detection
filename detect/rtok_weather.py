"""R-tok under v5 weather (docs/designs/r-tok-weather.md, pre-registered 6302e0b): the clean-trained seed 0 and 1 heads on degraded radar.

No head is retrained and nothing is reselected: each head keeps the NMS radius it selected on clean selection rows, the prior keeps its
clean K. Inputs, per condition (rain / snow / mud, S1-S4, configs/degradation_v5.yaml):
  R-tok, R-logits  GRT occ2d decoder tokens of the degraded radar, for the dev folds' test rows only (bev/grt_tokens_rows.py)
                   -> DATA/cache/grt_tokens/occ2d_small/v5/<cond>/<trace>/{tokens, rows}.npy, stamped v5_degradation.json
  R-map            the v5 weather probability maps, $V5_ROOT/cache/radar_bev/<cond>/<trace>/prob.npy (rows = the clean radar rows)
Commands (scripts/run_rtok_weather.sh drives them):
  rows             the row lists the token export reads (every dev fold's det-v1 test rows), the same for every condition
  infer  --cond C  GPU: alignment checks, then the 18 heads (3 folds x 2 seeds x 3 kinds) on C -> results/det_v1/rtok/weather/dets/
  score  --cond C --fold F --seed S   CPU: AP, the prior and the paired differences, S0-S3 -> weather/rtok_wreport_<F>_s<S>_<C>.json
  todo             the (cond, fold, seed) scores still missing, one per line
  report           the pre-registered outcome table -> weather/rtok_weather_report.md

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 python detect/rtok_weather.py infer --cond rain_s1 --device cuda:0
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from detect import rtok as R  # noqa: E402
from eval.rtok_report import CLASSES, FOLDS, NAMES, outcome  # noqa: E402
from eval.rtok_seeds import kind  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

WEATHERS, LEVELS, SEEDS = ("rain", "snow", "mud"), (1, 2, 3, 4), (0, 1)
CONDS = [f"{w}_s{l}" for w in WEATHERS for l in LEVELS]
TRACES = [t for f in FOLDS for t in R.FOLD_TRACES[f]]
TOKV5 = R.TOK_DIR / "v5"
ROWS_DIR = DATA / "cache/rtok_weather/rows"
WOUT = R.OUT / "weather"
SCORINGS = ("S0", "S1", "S2", "S3")
PRIMARY = (("rtok", "rmap"), ("rtok", "prior"))
SECONDARY = (("rtok", "rlogits"), ("rmap", "prior"))
MAX_LEVELS = 3                                   # sigmoid(W token + b) vs the stored v5 probability, as R.check_alignment


def v5_map_dir(cond: str, trace: str) -> Path:
    from sbev.common_v5 import radar_kind_dir
    return radar_kind_dir("radar_bev", cond) / trace


def v5_sha() -> str:
    from sbev.common_v5 import DEGRADATION_V5, config_sha256
    return config_sha256(DEGRADATION_V5)


def scored_rows(trace: str) -> np.ndarray:
    """The det-v1 test rows of a dev trace (rows index the clean radar cache), sorted."""
    from detect import head_a3 as A3
    fold = next(f for f in FOLDS if trace in R.FOLD_TRACES[f])
    return np.array(sorted(set(A3.test_rows(fold)[trace])), np.int64)


# ---------------------------------------------------------------- inputs

class WeatherInputs:
    """row_fn for R.infer under one condition: tokens through rows.npy, the R-map input from the v5 map (max over 4 azimuth columns)."""

    def __init__(self, cond: str, tok_dir: Path | None = None, map_dir=None):
        self.cond, self.tok_dir, self.map_dir = cond, tok_dir or TOKV5 / cond, map_dir or (lambda t: v5_map_dir(cond, t))
        self.tok, self.idx, self.prob = {}, {}, {}

    def token(self, trace: str, row: int) -> np.ndarray:
        if trace not in self.tok:
            from detect.gt_candidates import guard
            d = self.tok_dir / guard(trace)
            self.tok[trace] = np.load(d / "tokens.npy", mmap_mode="r")
            self.idx[trace] = {int(r): i for i, r in enumerate(np.load(d / "rows.npy"))}
        a = np.asarray(self.tok[trace][self.idx[trace][row]])
        return np.ascontiguousarray(a.reshape(R.NPA, R.NPR, 512).transpose(2, 0, 1))

    def prob_full(self, trace: str, row: int) -> np.ndarray:
        if trace not in self.prob:
            from detect.gt_candidates import guard
            self.prob[trace] = np.load(Path(self.map_dir(guard(trace))) / "prob.npy", mmap_mode="r")
        return np.asarray(self.prob[trace][row])

    def __call__(self, kind: str, trace: str, row: int) -> np.ndarray:
        if kind == "rmap":
            return self.prob_full(trace, row).reshape(R.NA, R.POOL, R.NR).max(1)
        return self.token(trace, row)


def logits_prob(tok: np.ndarray, w, b) -> np.ndarray:
    """[512, 64, 16] token map -> GRT's probability in its full layout [1024 az, 256 range], as R.check_alignment."""
    import torch
    q = torch.sigmoid(torch.from_numpy(tok.astype(np.float32)).permute(1, 2, 0).reshape(-1, 512) @ w.T + b).numpy()
    return q.reshape(R.NPA, R.NPR, 16, 16).transpose(0, 2, 1, 3).reshape(R.NA * R.POOL, R.NR)


def check_condition(cond: str) -> dict:
    """Refuse a condition whose inputs are not the pre-registered ones. -> per trace: rows, max gap to the v5 map, median gap to clean."""
    sha, w_b = v5_sha(), R.unpatch()
    inp, out = WeatherInputs(cond), {}
    for t in TRACES:
        d, m = TOKV5 / cond / t, v5_map_dir(cond, t)
        for f in (d / "meta.json", d / "v5_degradation.json", m / "meta.json", m / "v5_degradation.json"):
            assert f.exists(), f"{f} is missing"
        for f in (d / "v5_degradation.json", m / "v5_degradation.json"):
            assert json.loads(f.read_text())["sha256"] == sha, f"{f}: not built under configs/degradation_v5.yaml"
        rows = scored_rows(t)
        assert np.array_equal(np.load(d / "rows.npy"), rows), f"{d}: token rows are not the test rows"
        assert json.loads((d / "meta.json").read_text())["variant"] == cond, f"{d}/meta.json: another variant"
        ts_m, ts_c = np.load(m / "ts.npy"), np.load(DATA / "cache/radar_bev/clean" / t / "ts.npy")
        assert np.array_equal(ts_m, ts_c), f"{m}: v5 map rows are not the clean radar rows"
        clean = np.load(DATA / "cache/radar_bev/clean" / t / "prob.npy", mmap_mode="r")
        gaps, to_clean = [], []
        for r in rows[np.linspace(0, len(rows) - 1, 5).astype(int)]:
            p = logits_prob(inp.token(t, int(r)), *w_b) * 255
            gaps.append(float(np.abs(p - inp.prob_full(t, int(r)).astype(np.float32)).max()))
            to_clean.append(float(np.abs(p - np.asarray(clean[r]).astype(np.float32)).max()))
        assert max(gaps) < MAX_LEVELS, f"{cond} {t}: sigmoid(Wt + b) differs from the v5 map by {max(gaps):.2f} levels"
        out[t] = {"rows": int(len(rows)), "max_levels_to_v5": round(max(gaps), 2), "median_levels_to_clean": round(float(np.median(to_clean)), 1)}
    return out


# ---------------------------------------------------------------- commands

def save(path: Path, write, mode: str = "wb") -> None:
    """write(file) into a temporary file, closed, then renamed into place: a reader never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, mode) as fh:
        write(fh)
    os.replace(tmp, path)


def cmd_rows(a) -> None:
    for t in TRACES:
        rows = scored_rows(t)
        for c in CONDS:
            f = ROWS_DIR / t / f"{c}.npy"
            if not (f.exists() and np.array_equal(np.load(f), rows)):
                save(f, lambda fh: np.save(fh, rows))
        print(t, len(rows), "rows")


def dets_path(cond: str, fold: str, seed: int) -> Path:
    return WOUT / "dets" / f"{cond}_{fold}_s{seed}.pkl"


def cmd_infer(a) -> None:
    """All 18 heads on one condition. Each batch's input is read once and fed to every head that takes it."""
    import torch
    check = check_condition(a.cond)
    print(json.dumps(check), flush=True)
    inp = WeatherInputs(a.cond)
    for fold in FOLDS:
        todo = [s for s in SEEDS if not dets_path(a.cond, fold, s).exists()]
        if not todo:
            continue
        keys = R.fold_rows(fold)["test"]
        heads = {(k, s): R.load_head(k, fold, s, a.device) for k in R.KINDS for s in todo}
        dets = {(k, s): [] for k in R.KINDS for s in todo}
        with torch.no_grad():
            for k0 in range(0, len(keys), a.batch):
                chunk, xs = keys[k0:k0 + a.batch], {}
                for kind in R.KINDS:
                    src = "map" if kind == "rmap" else "tok"
                    if src not in xs:
                        xs[src] = torch.from_numpy(np.stack([inp(kind, t, r) for t, r in chunk]))
                    x = R.to_input(kind, xs[src], a.device)
                    for s in todo:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            hm, reg = heads[(kind, s)][0](x)
                        dets[(kind, s)] += R.decode(hm.float(), reg.float())
        for s in todo:
            obj = {"cond": a.cond, "fold": fold, "seed": s, "check": check, "nms": {k: heads[(k, s)][1] for k in R.KINDS},
                   "dets": {k: dict(zip(keys, dets[(k, s)])) for k in R.KINDS}}
            save(dets_path(a.cond, fold, s), lambda fh: pickle.dump(obj, fh))
        print(f"{a.cond} {fold}: {len(keys)} rows, seeds {todo}", flush=True)


def report_path(cond: str, fold: str, seed: int) -> Path:
    return WOUT / f"rtok_wreport_{fold}_s{seed}_{cond}.json"


def cmd_score(a) -> None:
    obj = pickle.load(open(dets_path(a.cond, a.fold, a.seed), "rb"))
    assert (obj["cond"], obj["fold"], obj["seed"]) == (a.cond, a.fold, a.seed), "detections of another run"
    setup = R.score_setup(a.fold, "frozen")
    keys = setup[2]
    missing = [k for k in keys if k not in obj["dets"]["rtok"]]
    assert not missing, f"{len(missing)} test rows without detections"
    dets = {k: {key: obj["dets"][k][key] for key in keys} for k in R.KINDS}
    rep = {"cond": a.cond, "fold": a.fold, "seed": a.seed, "labels": "frozen", "provisional": False, "frames": len(keys), "blocks": setup[4],
           "check": obj["check"], "scorings": R.score_dets(setup, dets, obj["nms"])}
    save(report_path(a.cond, a.fold, a.seed), lambda fh: json.dump(rep, fh, indent=1), "w")
    print("->", report_path(a.cond, a.fold, a.seed))


def cmd_todo(a) -> None:
    for c in CONDS:
        for f in FOLDS:
            for s in SEEDS:
                if dets_path(c, f, s).exists() and not report_path(c, f, s).exists():
                    print(c, f, s)


# ---------------------------------------------------------------- the pre-registered reading (design §4)

def verdict(labels: list) -> str:
    """6 labels (3 folds x 2 seeds) of one comparison, condition and class -> holds / partial / lost, with any `worse` reported."""
    ks = [kind(l) for l in labels]
    nb, nw = ks.count("better"), ks.count("worse")
    v = "holds" if nb == len(ks) else "lost" if nb == 0 else "partial"
    return v + (f", worse on {nw}" if nw else "")


def level_reading(verdicts: list) -> str:
    """Verdicts at S1..S4 -> the highest level at which the lead holds, and whether the pattern is monotone (no smoothing)."""
    rank = {"holds": 2, "partial": 1, "lost": 0}
    r = [rank[v.split(",")[0]] for v in verdicts]
    held = [LEVELS[i] for i, x in enumerate(r) if x == 2]
    top = f"S{max(held)}" if held else "none"
    mono = all(a >= b for a, b in zip(r, r[1:]))
    return f"highest level held: {top}; " + ("monotone" if mono else "NOT monotone")


def cell(reps: dict, cond: str, fold: str, seed: int, sc: str, x: str, y: str, g: str) -> dict:
    return reps[(cond, fold, seed)]["scorings"][sc]["paired"][f"{x} - {y} / {g}"]


def labels6(reps, cond, sc, x, y, g) -> list:
    return [outcome(cell(reps, cond, f, s, sc, x, y, g)["ci"]) for f in FOLDS for s in SEEDS]


def short(label: str) -> str:
    return {"better": "B", "worse": "W", "unresolved": "u"}[kind(label)]


def report(reps: dict, clean: dict) -> list:
    """reps[(cond, fold, seed)] = a weather report JSON, clean[(fold, seed)] = the clean R-tok report. -> markdown lines."""
    if any(r["provisional"] for r in list(reps.values()) + list(clean.values())):
        raise SystemExit("provisional labels: not a result")
    L = ["# R-tok under v5 weather (pre-registered: docs/designs/r-tok-weather.md, 6302e0b)", "",
         "Heads: the clean-trained seed 0 and seed 1 R-tok, R-logits and R-map, unchanged; NMS radius and prior K as selected on clean rows. "
         "Radar degraded by configs/degradation_v5.yaml (rows checked against the v5 maps). Labels det-gt-v1-dev (frozen; clean-LiDAR ground truth for "
         "every condition). AP in [0, 10) m; 95 % paired 10 s block bootstrap per seed. A result under the v5 simulator (ASSUMED terms), radar only.", "",
         "Labels in the 6-label cells, fold order fifth, central, ptbreeze, each as seed 0 seed 1: B better, W worse, u unresolved.", "",
         "## Primary outcome per condition and class (S0)", "",
         "| condition | class | R-tok − R-map labels | verdict | R-tok − prior labels | verdict |", "|---|---|---|---|---|---|"]
    lab = lambda c, sc, x, y, g: " · ".join(" ".join(short(l) for l in labels6(reps, c, sc, x, y, g)[2 * i:2 * i + 2]) for i in range(3))  # noqa: E731
    for c in CONDS:
        for g in CLASSES:
            L.append(f"| {c} | {g} | {lab(c, 'S0', 'rtok', 'rmap', g)} | {verdict(labels6(reps, c, 'S0', 'rtok', 'rmap', g))} | "
                     f"{lab(c, 'S0', 'rtok', 'prior', g)} | {verdict(labels6(reps, c, 'S0', 'rtok', 'prior', g))} |")
    L += ["", "## Reading over levels (S0)", "", "| weather | class | comparison | S1 | S2 | S3 | S4 | reading |", "|---|---|---|---|---|---|---|---|"]
    for wth in WEATHERS:
        for g in CLASSES:
            for x, y in PRIMARY:
                vs = [verdict(labels6(reps, f"{wth}_s{l}", "S0", x, y, g)) for l in LEVELS]
                L.append(f"| {wth} | {g} | {NAMES[x]} − {NAMES[y]} | " + " | ".join(vs) + f" | {level_reading(vs)} |")
    L += ["", "## Secondary (R-tok − R-logits) and context (R-map − prior), S0", "",
          "| condition | class | R-tok − R-logits labels | verdict | R-map − prior labels | verdict |", "|---|---|---|---|---|---|"]
    for c in CONDS:
        for g in CLASSES:
            L.append(f"| {c} | {g} | {lab(c, 'S0', 'rtok', 'rlogits', g)} | {verdict(labels6(reps, c, 'S0', 'rtok', 'rlogits', g))} | "
                     f"{lab(c, 'S0', 'rmap', 'prior', g)} | {verdict(labels6(reps, c, 'S0', 'rmap', 'prior', g))} |")
    L += ["", "## Sensitivity: the primary verdicts under S1-S3", "",
          "| condition | class | R-tok − R-map S0 / S1 / S2 / S3 | R-tok − prior S0 / S1 / S2 / S3 |", "|---|---|---|---|"]
    for c in CONDS:
        for g in CLASSES:
            L.append(f"| {c} | {g} | " + " | ".join(" / ".join(verdict(labels6(reps, c, sc, x, y, g)).split(",")[0] for sc in SCORINGS) for x, y in PRIMARY) + " |")
    L += ["", "## Paired AP differences (S0), mean over the two seeds, with the per-seed labels", "",
          "| condition | class | comparison | fifth | central | ptbreeze |", "|---|---|---|---|---|---|"]
    for c in CONDS:
        for g in CLASSES:
            for x, y in PRIMARY:
                cells = []
                for f in FOLDS:
                    ds = [cell(reps, c, f, s, "S0", x, y, g) for s in SEEDS]
                    cells.append(f"{np.mean([d['diff'] for d in ds]):+.3f} ({', '.join(short(outcome(d['ci'])) for d in ds)}; "
                                 f"±{np.mean([(d['ci'][1] - d['ci'][0]) / 2 for d in ds]):.2f})")
                L.append(f"| {c} | {g} | {NAMES[x]} − {NAMES[y]} | " + " | ".join(cells) + " |")
    L += ["", "## AP (S0), mean over the two seeds, and the drop from clean (descriptive, no label)", "",
          "| condition | class | fold | R-tok | R-logits | R-map | prior | R-tok − clean | R-map − clean |", "|---|---|---|---|---|---|---|---|---|"]
    ap = lambda rep, m, g: rep["scorings"]["S0"]["ap_near"][f"{m}/{g}"]["ap"]  # noqa: E731
    for g in CLASSES:
        for f in FOLDS:
            cl = {m: np.mean([ap(clean[(f, s)], m, g) for s in SEEDS]) for m in ("rtok", "rlogits", "rmap", "prior")}
            L.append(f"| clean | {g} | {f} | " + " | ".join(f"{cl[m]:.3f}" for m in ("rtok", "rlogits", "rmap", "prior")) + " | — | — |")
            for c in CONDS:
                w = {m: np.mean([ap(reps[(c, f, s)], m, g) for s in SEEDS]) for m in ("rtok", "rlogits", "rmap", "prior")}
                L.append(f"| {c} | {g} | {f} | " + " | ".join(f"{w[m]:.3f}" for m in ("rtok", "rlogits", "rmap", "prior"))
                         + f" | {w['rtok'] - cl['rtok']:+.3f} | {w['rmap'] - cl['rmap']:+.3f} |")
    chk = {c: max(reps[(c, FOLDS[0], 0)]["check"][t]["max_levels_to_v5"] for t in TRACES) for c in CONDS}
    L += ["", "## Input check", "", "Per condition, the largest gap between sigmoid(W token + b) and the stored v5 map on 5 checked rows per trace (levels of 255; refused at 3): "
          + ", ".join(f"{c} {v:.2f}" for c, v in chk.items()) + ".", "",
          f"Multiplicity: {len(CONDS)} conditions x 2 classes x 3 folds x 2 seeds = 144 labels per comparison, no correction; claims only at the condition x class level "
          "(the 6-label rule). Two seeds do not estimate head-training variance."]
    return L


def cmd_report(a) -> None:
    reps = {(c, f, s): json.load(open(report_path(c, f, s))) for c in CONDS for f in FOLDS for s in SEEDS}
    clean = {(f, s): json.load(open(R.OUT / f"rtok_report_{f}_s{s}.json")) for f in FOLDS for s in SEEDS}
    L = report(reps, clean)
    (WOUT / "rtok_weather_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["rows", "infer", "score", "todo", "report"])
    ap.add_argument("--cond", choices=CONDS)
    ap.add_argument("--fold", choices=FOLDS)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    if a.cmd in ("infer", "score"):
        assert a.cond, "--cond"
    if a.cmd == "score":
        assert a.fold and a.seed is not None, "--fold, --seed"
    {"rows": cmd_rows, "infer": cmd_infer, "score": cmd_score, "todo": cmd_todo, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
