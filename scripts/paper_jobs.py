"""Queue the paper's Phase-1 runs (docs/paper-implementation-plan.md; ids `pp_*`) and write their configs.

  python scripts/paper_jobs.py [--list]

Append-only and idempotent: a job whose id is already queued with the same command is skipped; the same id with a
different command is an error once the job has started (a changed command needs a fresh id, e.g. `_v2`, or its `.done`
state would hide the change); a job that has not started is replaced (job_queue.py: a later line with the same id wins). Configs `configs/fusion/pp_<run>.yaml` are derived from the static `avail_resid_g.yaml` (never by re-running
`scripts/avail_jobs.py`). Every GPU chain waits for `queue/state/ok_phase1.done` (Po-Lin, `scripts/mark_done.sh`).
Fusion recipe (plan section 2): train --resume --train-only -> thresholds on validation (2 .. -6) -> predict, then the
reports (CPU) against the residual baseline `avail_resid_g1`.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.sweep_jobs import GRT, ROOT  # noqa: E402

BASE = "avail_resid_g"  # S2-S3 training, g_ LiDAR + tc_ camera caches, residual-on-radar gated head
REF = "avail_resid_g1"
_base = yaml.safe_load(open(REPO / f"configs/fusion/{BASE}.yaml"))
_clean = {k: v for k, v in _base["scenarios"].items() if k in ("clean", "lidar_dropout")}
B1 = {"inputs": "entropy", "model!": {"type": "entropy", "base_channels": 16, "depth": 4}}
# run -> (one-line why, changes to the base config: a dict merges, a key ending in "!" replaces)
ATT = {"inputs": "physics", "model": {"pooling": "attenuation"}}
# Stage 1 (Phase 1b, 10/09): 1 / sigmoid(-4) - 1 = 53.6 puts BCE's operating point at the reference's validation R threshold
POS_W = round(1 / (1 / (1 + 2.718281828 ** 4)) - 1, 1)
RUNS = {
    "pp_resid_cal": ("P1.1 calibrated anchor: residual base = (logit p_R - logit tau_R) / T, T learned",
                     {"model": {"anchor_temp": "learn"}}),
    "pp_b1_clean": ("B1 Seeing Through Fog, faithful: entropy-steered U-Net, trained on clean data only (+ sensor dropout)",
                    {**B1, "scenarios!": _clean, "augment!": None,
                     "eval_scenarios!": {k: v for k, v in (_base["scenarios"] | _base["eval_scenarios"]).items() if k not in _clean}}),
    "pp_b1_mix": ("B1 Seeing Through Fog on our recipe: entropy-steered U-Net, trained on the S2-S3 mix", B1),
    "pp_att_mono": ("Phase 1b A: attenuation pooling, a_m = sigmoid(k_m (u_m - c_m)) on the measured availability u_m",
                    {**ATT, "model": {**ATT["model"], "exponent": "monotone"}, "predict_drops!": [[], ["lidar"], ["camera"], ["lidar", "camera"]]}),
    "pp_att_phys": ("Phase 1b A: attenuation pooling, a_m = u_m (no learned parameter)",
                    {**ATT, "model": {**ATT["model"], "exponent": "physics"}, "predict_drops!": [[], ["lidar"], ["camera"], ["lidar", "camera"]]}),
    "pp_att_mono_dl": ("Phase 1b A + C: pp_att_mono with BCE positive_weight = 1 / sigmoid(t_R) - 1 (t_R = -4, the reference's validation R threshold)",
                       {**ATT, "model": {**ATT["model"], "exponent": "monotone"}, "loss": {"positive_weight": POS_W},
                        "predict_drops!": [[], ["lidar"], ["camera"], ["lidar", "camera"]]}),
    "pp_att_phys_cal": ("Phase 1b A, calibrated: pp_att_phys with u scaled by the clean per-column p10 (clean sensor -> u ~ 1); replaces pp_att_mono_dl (confounded by the failed monotone gate, stopped 10/09 23:20)",
                        {**ATT, "inputs": "physics_p10", "model": {**ATT["model"], "exponent": "physics"},
                         "predict_drops!": [[], ["lidar"], ["camera"], ["lidar", "camera"]]}),
    "pp_b2_raf_v2": ("B2 RAF (Park et al., ECCV 2026) on the BEV grid: camera reliability map with direct agreement supervision, our recipe (v2: autocast-safe reliability loss; pp_b2_raf failed 10/10)",
                  {"inputs": "base", "model!": {"type": "raf", "base_channels": 16, "depth": 4},
                   "predict_drops!": [[], ["lidar"], ["camera"], ["lidar", "camera"]]}),
    "pp_att_phys_dz": ("Phase 1b A, dead zone: physics gate a = clip((u - 0.25) / 0.25, 0, 1) on the clean-p10 scale (off below a quarter of clean p10, fully on above half); no learned parameter. NOT QUEUED until Po-Lin OKs the extra ~10.5 GPU-h (10/10)",
                       {**ATT, "inputs": "physics_p10", "model": {**ATT["model"], "exponent": "physics_dz", "dz_lo": 0.25, "dz_hi": 0.5},
                        "predict_drops!": [[], ["lidar"], ["camera"], ["lidar", "camera"]]}),
}


def hahner_jobs() -> list[dict]:
    hv = " ".join(f"hsmoke:{l}" for l in HAHNER_LEVELS)
    # _v2 (10/08): HahnerFog gained their range noise; the noise-free caches of pp_hlid_outdoor_fifth are superseded
    old = " ".join(f"{ROOT}/cache/lidar_bev/g_hsmoke_s{l}/outdoor/fifth" for l in HAHNER_LEVELS)
    return [{"id": "pp_hahner_tables", "kind": "cpu", "after": [],
             "cmd": f"{GRT} augment/lidar_fog_hahner.py --tables {HAHNER_ALPHAS} --jobs 6"},
            {"id": "pp_hlid_outdoor_fifth_v2", "kind": "cpu", "after": ["pp_hahner_tables"],
             "cmd": f"rm -rf {old} && {GRT} bev/lidar_observability.py --trace outdoor/fifth --prefix g_ --variants {hv} --jobs 8"}]


def predict_jobs(run: str, cfg: str, src: str, scenarios: list[str]) -> list[dict]:
    short = run.removeprefix("pp_")
    f = ROOT / "results/fusion"
    gpu = [f"mkdir -p {f}/{run}/fold_fifth", f"ln -f {f}/{src}/fold_fifth/best.pt {f}/{run}/fold_fifth/best.pt",
           f"cp {f}/{src}/fold_fifth/thresholds.json {f}/{run}/fold_fifth/thresholds.json",
           f"{GRT} fusion/train.py --run {run} --fold fifth --config {cfg} --folds configs/fusion/folds_s4.yaml "
           f"--device cuda:0 --predict-only --resume --scenarios {' '.join(scenarios)}"]
    gpu += [f"{GRT} eval/chamfer_eval.py --name L_g_hsmoke_s{l}_fov56 --pred bev:{ROOT}/cache/lidar_bev/g_hsmoke_s{l} "
            f"--az-min -55.9 --az-max 56.3 --traces outdoor/fifth --device cuda:0" for l in HAHNER_LEVELS]
    pairs = " ".join(f"--pair fusion_{run}_hsmoke_s{l}_{m} fusion_{src}_smoke_s{l}_{m}"
                     for l in HAHNER_LEVELS for m in ("CLR", "CR", "LR"))
    pairs += " " + " ".join(f"--pair L_g_hsmoke_s{l}_fov56 L_g_smoke_s{l}_fov56" for l in HAHNER_LEVELS)
    cpu = f"{GRT} eval/bootstrap_ci.py {pairs} --name ci_{run}_vs_own_simulator"
    after = ["ok_phase1", "pp_hlid_outdoor_fifth_v2"] + ([f"pp_fusion_{src.removeprefix('pp_')}"] if src.startswith("pp_") else [])
    return [{"id": f"pp_predict_{short}", "kind": "gpu", "after": after, "cmd": " && ".join(gpu)},
            {"id": f"pp_report_{short}", "kind": "cpu", "after": [f"pp_predict_{short}"], "cmd": cpu}]
ENTROPY_AFTER = {"pp_b1_clean", "pp_b1_mix"}  # runs that need the entropy exports
# P2.4 (pulled into Phase 1, 10/08): smoke S2-S4 LiDAR from the mismatched Hahner simulator (augment/lidar_fog_hahner.py,
# CC BY-NC research code: never part of the Oshkosh deliverable, CLAUDE.md rule 11); radar / camera as in smoke_s<L>
HAHNER_LEVELS = (2, 3, 4)
HAHNER_ALPHAS = "0.07824 0.1956 0.7824"  # = augment/lidar_weather.LidarWeather("smoke", L).alpha for L = 2, 3, 4
HAHNER_SCEN = {f"hsmoke_s{l}": {"radar": f"smoke_s{l}", "lidar": f"g_hsmoke_s{l}", "camera": f"tc_smoke_s{l}"}
               for l in HAHNER_LEVELS}
# prediction-only runs of an existing checkpoint: run -> (why, config delta, source run, scenarios)
PREDICT = {
    "pp_g1_hahner": ("P2.4: avail_resid_g1 (checkpoint + thresholds) on smoke S2-S4 LiDAR from the Hahner simulator",
                     {"eval_scenarios!": HAHNER_SCEN}, REF, list(HAHNER_SCEN)),
}
for _r in ("pp_att_mono", "pp_att_phys", "pp_att_phys_cal", "pp_att_phys_dz"):  # Stage 1: the Hahner check of every A run
    PREDICT[_r.replace("pp_", "pp_h_")] = (f"Hahner smoke S2-S4 check of {_r}", {**RUNS[_r][1], "eval_scenarios!": HAHNER_SCEN},
                                           _r, list(HAHNER_SCEN))
QUEUED: dict = {}  # jobs.jsonl as read by main()


def write_config(run: str, why: str, delta: dict) -> str:
    cfg = yaml.safe_load(open(REPO / f"configs/fusion/{BASE}.yaml"))
    for k, v in delta.items():
        if k.endswith("!"):
            cfg[k[:-1]] = v
        else:
            cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) else v
    path = f"configs/fusion/{run}.yaml"
    text = (f"# Written by scripts/paper_jobs.py: configs/fusion/{BASE}.yaml + {json.dumps(delta)}\n# {why}\n"
            + yaml.safe_dump(cfg, sort_keys=False))
    old = (REPO / path).read_text() if (REPO / path).exists() else None
    if old not in (None, text) and f"pp_fusion_{run.removeprefix('pp_')}" in QUEUED:
        sys.exit(f"{path} would change under a queued run: give the run a new name")
    (REPO / path).write_text(text)
    return path


def fusion_jobs(run: str, cfg: str, after: list[str]) -> list[dict]:
    short = run.removeprefix("pp_")
    gated = yaml.safe_load(open(REPO / cfg))["model"]["type"] == "gated"
    common = f"--run {run} --fold fifth --config {cfg}"
    train = f"{GRT} fusion/train.py {common} --folds configs/fusion/folds_s4.yaml --device cuda:0"
    gpu = [f"{train} --resume --train-only",
           f"{GRT} fusion/pick_threshold.py {common} --thresholds 2 1 0 -1 -2 -3 -4 -5 -6 --write",
           f"{train} --predict-only --resume"]
    gpu += [f"{GRT} eval/resid_threshold_check.py --run {run} --config {cfg} --device cuda:0"] if gated else []
    cpu = [f"{GRT} eval/make_tables.py --run {run} --fold fifth --camera tc_ --radar t_ --lidar g_"]
    cpu += [f"{GRT} eval/weights_figure.py --run {run} --fold fifth", f"{GRT} eval/avail_report.py --run {run} --ref {REF}"] if gated else []
    cpu += [f"{GRT} eval/claim_report.py --run {run} --ref {REF} --rows 16 21 21nomud",
            f"{GRT} eval/bootstrap_ci.py --run {run} --ref {REF}"]
    return [{"id": f"pp_fusion_{short}", "kind": "gpu", "after": ["ok_phase1"] + after, "cmd": " && ".join(gpu)},
            {"id": f"pp_tables_{short}", "kind": "cpu", "after": [f"pp_fusion_{short}"], "cmd": " && ".join(cpu)}]


def entropy_jobs(queued: dict) -> list[dict]:
    """B1's measurement-entropy exports: the av_cq_* / av_gobs_* commands (same traces and variants) + --entropy."""
    out = []
    for jid, j in queued.items():
        for src, dst in (("av_cq_", "pp_ent_cam_"), ("av_gobs_", "pp_ent_lid_")):
            if jid.startswith(src):
                out.append({"id": dst + jid[len(src):], "kind": "cpu", "after": [], "cmd": j["cmd"] + " --entropy"})
    return sorted(out, key=lambda j: j["id"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--list", action="store_true", help="print the jobs, queue nothing")
    args = p.parse_args()
    f = ROOT / "queue/jobs.jsonl"
    queued = {}
    for line in f.read_text().splitlines():
        if line.strip():
            j = json.loads(line)
            queued[j["id"]] = j
    QUEUED.update(queued)
    ent = entropy_jobs(queued)
    jobs = ent[:]
    prev = []
    for run, (why, delta) in RUNS.items():
        after = ([j["id"] for j in ent] if run in ENTROPY_AFTER else []) + prev  # GPU runs in the order of RUNS
        jobs += fusion_jobs(run, write_config(run, why, delta), after)
        prev = [] if (ROOT / "queue/state" / f"{jobs[-2]['id']}.failed").exists() else [jobs[-2]["id"]]  # a failed run blocks nothing
    jobs += hahner_jobs()
    for run, (why, delta, src, scen) in PREDICT.items():
        jobs += predict_jobs(run, write_config(run, why, delta), src, scen)
    new = []
    if not (ROOT / "queue/state/ok_stage1_extra.done").exists():  # Po-Lin's OK for the run beyond the Stage 1 block
        jobs = [j for j in jobs if "att_phys_dz" not in j["id"]]
    for j in jobs:
        if j["id"] in queued:
            if queued[j["id"]] == j:
                continue
            if any((ROOT / "queue/state" / f"{j['id']}.{s}").exists() for s in ("done", "failed", "running")):
                sys.exit(f"{j['id']} has started with a different command: give the changed job a new id")
        new.append(j)
    for j in jobs:
        print(("new  " if j in new else "kept ") + j["id"], "after", j["after"])
    if not args.list and new:
        with open(f, "a") as out:
            out.writelines(json.dumps(j) + "\n" for j in new)


if __name__ == "__main__":
    main()
