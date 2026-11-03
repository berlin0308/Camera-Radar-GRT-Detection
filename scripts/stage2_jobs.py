"""Queue Phase 1b Stage 2 (E + D paper, decided 10/11; `docs/phase1b-plan.md` §2 Stage 2): ids `s2_*`.

  python scripts/stage2_jobs.py [--list]

Second fold `ptbreeze` (bike/ptbreeze.back + .out held out; fifth joins the training traces) for the reference head
g1, the physics gate `att_phys_cal` and the selector D; two more seeds of g1 on fifth; the Hahner transfer on ptbreeze.
Caches the ptbreeze traces lack as a *test* location are built first (S1 / S4 radar, camera, LiDAR; thresholded radar
`t_*` from a fold-specific pick; single-sensor scores pooled by eval/merge_single.py). Append-only / idempotent like
scripts/paper_jobs.py (a job id already queued with the same command is skipped; a changed command on a started job
is an error). Budget ≈ 50 GPU-h, approved by Po-Lin 10/11 ("(a), do it to completion").
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.paper_jobs import HAHNER_LEVELS, HAHNER_SCEN, QUEUED, REF, RUNS, write_config  # noqa: E402
from scripts.sweep_jobs import GRT, ROOT  # noqa: E402

FOLD = "ptbreeze"
PTB = ["bike/ptbreeze.back", "bike/ptbreeze.out"]
PTB_ARG = " ".join(PTB)
NEW_LEVELS = (1, 4)                       # the training traces hold S2 / S3 only
CONDS_R = ("mud", "rain", "smoke", "snow")  # radar is degraded in these (night radar = clean)
CONDS_C = ("mud", "night", "rain", "smoke", "snow")
RT_JSON = f"{ROOT}/results/sweep/radar_threshold_{FOLD}.json"
NO_CL = [[], ["lidar"], ["camera"], ["lidar", "camera"]]
F = ROOT / "results/fusion"


def tid(t: str) -> str:
    return t.replace("/", "_")


def cache_jobs() -> tuple[list[dict], list[str], list[str]]:
    """-> (jobs, ids every fusion run on the fold waits for, ids the single-sensor scores wait for)."""
    jobs, need = [], []
    for c in CONDS_R:
        for l in NEW_LEVELS:
            jobs.append({"id": f"s2_r_{c}_s{l}_ptb", "kind": "gpu", "after": [],
                         "cmd": f"{GRT} bev/grt_to_bev.py --variant {c}_s{l} --degrade {c}:{l} --traces {PTB_ARG} "
                                f"--device cuda:0 --workers 8"})
            need.append(jobs[-1]["id"])
    cam = " ".join(f"{c}:{l}" for l in NEW_LEVELS for c in CONDS_C)
    jobs.append({"id": "s2_tc_pred_ptb", "kind": "gpu", "after": [],
                 "cmd": f"{GRT} camnet/predict.py --run tc_v1 --traces {PTB_ARG} --variants {cam} --device cuda:0"})
    jobs.append({"id": "s2_cq_ptb", "kind": "cpu", "after": ["s2_tc_pred_ptb"],
                 "cmd": f"{GRT} bev/camera_quality.py --traces {PTB_ARG} --variants {cam}"})
    need += ["s2_cq_ptb"]
    lid = " ".join(f"{c}:{l}" for c in CONDS_R for l in NEW_LEVELS) + " " + " ".join(f"hsmoke:{l}" for l in HAHNER_LEVELS)
    for t in PTB:
        jobs.append({"id": f"s2_lid_{tid(t)}", "kind": "cpu", "after": ["pp_hahner_tables"],
                     "cmd": f"{GRT} bev/lidar_observability.py --trace {t} --prefix g_ --variants {lid} --jobs 8 && "
                            f"{GRT} bev/lidar_clutter.py --traces {t}"})
        need.append(jobs[-1]["id"])
    # thresholded radar for the fold: pick on the fold's validation frames (fifth is a training trace here), export t_*
    jobs.append({"id": "s2_rt_pick_ptb", "kind": "gpu", "after": [],
                 "cmd": f"{GRT} eval/radar_threshold.py pick --fold {FOLD} --out {RT_JSON} --device cuda:0"})
    radar_ids = [j["id"] for j in jobs if j["id"].startswith("s2_r_")]
    for t in PTB:
        jobs.append({"id": f"s2_rt_export_{tid(t)}", "kind": "cpu", "after": ["s2_rt_pick_ptb"] + radar_ids,
                     "cmd": f"{GRT} eval/radar_threshold.py export --trace {t} --json {RT_JSON}"})
        need.append(jobs[-1]["id"])
    singles = []
    for t in PTB:
        jobs.append({"id": f"s2_single_{tid(t)}", "kind": "gpu", "after": list(need),
                     "cmd": f"{GRT} eval/sweep_eval.py single --trace {t} --device cuda:0"})
        singles.append(jobs[-1]["id"])
    jobs.append({"id": "s2_single_merge", "kind": "cpu", "after": singles,
                 "cmd": f"{GRT} eval/merge_single.py --fold {FOLD} --traces {PTB_ARG}"})
    return jobs, need, ["s2_single_merge"]


def fusion_jobs(run: str, cfg: str, fold: str, ref: str, after: list[str], tables_after: list[str]) -> list[dict]:
    short = run.removeprefix("pp_")
    gated = yaml.safe_load(open(REPO / cfg))["model"]["type"] == "gated"
    common = f"--run {run} --fold {fold} --config {cfg}"
    train = f"{GRT} fusion/train.py {common} --folds configs/fusion/folds_s4.yaml --device cuda:0"
    gpu = [f"{train} --resume --train-only",
           f"{GRT} fusion/pick_threshold.py {common} --thresholds 2 1 0 -1 -2 -3 -4 -5 -6 --write",
           f"{train} --predict-only --resume"]
    gpu += [f"{GRT} eval/resid_threshold_check.py --run {run} --config {cfg} --fold {fold} --device cuda:0"] if gated else []
    traces = PTB if fold == FOLD else ["outdoor/fifth"]
    tr = (PTB[0] if len(PTB) == 1 else fold) if fold == FOLD else "outdoor/fifth"   # a one-trace fold scores by its trace path
    cpu = [f"{GRT} eval/make_tables.py --run {run} --fold {fold} --trace {tr} --camera tc_ --radar t_ --lidar g_"]
    cpu += [f"{GRT} eval/weights_figure.py --run {run} --fold {fold} --trace {traces[0]}",
            f"{GRT} eval/avail_report.py --run {run} --ref {ref} --fold {fold} --trace {tr}"] if gated else []
    cpu += [f"{GRT} eval/claim_report.py --run {run} --ref {ref} --fold {fold} --trace {tr} --rows 16 21 21nomud"]
    cpu += [f"{GRT} eval/bootstrap_ci.py --run {run} --ref {ref} --trace {t} --name ci_{run}_vs_{ref}_{tid(t)}" for t in traces]
    return [{"id": f"s2_fusion_{short}", "kind": "gpu", "after": after, "cmd": " && ".join(gpu)},
            {"id": f"s2_tables_{short}", "kind": "cpu", "after": [f"s2_fusion_{short}"] + tables_after, "cmd": " && ".join(cpu)}]


def hahner_jobs(run: str, cfg: str, src: str) -> list[dict]:
    """Prediction-only Hahner smoke on the ptbreeze fold with `src`'s checkpoint and thresholds."""
    short = run.removeprefix("pp_")
    gpu = [f"mkdir -p {F}/{run}/fold_{FOLD}", f"ln -f {F}/{src}/fold_{FOLD}/best.pt {F}/{run}/fold_{FOLD}/best.pt",
           f"cp {F}/{src}/fold_{FOLD}/thresholds.json {F}/{run}/fold_{FOLD}/thresholds.json",
           f"{GRT} fusion/train.py --run {run} --fold {FOLD} --config {cfg} --folds configs/fusion/folds_s4.yaml "
           f"--device cuda:0 --predict-only --resume --scenarios {' '.join(HAHNER_SCEN)}"]
    gpu += [f"{GRT} eval/chamfer_eval.py --name L_g_hsmoke_s{l}_fov56 --pred bev:{ROOT}/cache/lidar_bev/g_hsmoke_s{l} "
            f"--az-min -55.9 --az-max 56.3 --traces {PTB_ARG} --device cuda:0" for l in HAHNER_LEVELS]
    pairs = " ".join(f"--pair fusion_{run}_hsmoke_s{l}_{m} fusion_{src}_smoke_s{l}_{m}"
                     for l in HAHNER_LEVELS for m in ("CLR", "CR", "LR"))
    pairs += " " + " ".join(f"--pair L_g_hsmoke_s{l}_fov56 L_g_smoke_s{l}_fov56" for l in HAHNER_LEVELS)
    cpu = [f"{GRT} eval/bootstrap_ci.py {pairs} --trace {t} --name ci_{run}_vs_own_simulator_{tid(t)}" for t in PTB]
    cpu += [f"{GRT} eval/selector.py --run {src} --hahner {run} --trace {t}" for t in PTB] if src.endswith("g1_ptb") else []
    return [{"id": f"s2_predict_{short}", "kind": "gpu", "after": [f"s2_fusion_{src.removeprefix('pp_')}"], "cmd": " && ".join(gpu)},
            {"id": f"s2_report_{short}", "kind": "cpu", "after": [f"s2_predict_{short}"], "cmd": " && ".join(cpu)}]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    f = ROOT / "queue/jobs.jsonl"
    queued = {}
    for line in f.read_text().splitlines():
        if line.strip():
            j = json.loads(line)
            queued[j["id"]] = j
    QUEUED.update(queued)
    jobs, need, singles = cache_jobs()
    # fold ptbreeze: g1 (reference head, its own reference) and the physics gate; D from g1's per-mode metrics
    g1 = write_config("pp_g1_ptb", "Stage 2: the reference head avail_resid_g on fold ptbreeze", {})
    cal = write_config("pp_cal_ptb", "Stage 2: pp_att_phys_cal (physics gate, clean-p10 scale) on fold ptbreeze",
                       RUNS["pp_att_phys_cal"][1])
    jobs += fusion_jobs("pp_g1_ptb", g1, FOLD, "pp_g1_ptb", ["ok_phase1"] + need, singles)
    jobs += fusion_jobs("pp_cal_ptb", cal, FOLD, "pp_g1_ptb", ["ok_phase1", "s2_fusion_g1_ptb"], ["s2_tables_g1_ptb"])
    # two more seeds of g1 on fifth
    prev = "s2_fusion_cal_ptb"
    for seed in (1, 2):
        c = write_config(f"pp_g1_s{seed}", f"Stage 2: avail_resid_g with train.seed {seed} (seed variance of the reference head)",
                         {"train": {"seed": seed}, "predict_drops!": NO_CL})
        jobs += fusion_jobs(f"pp_g1_s{seed}", c, "fifth", REF, ["ok_phase1", prev], [])
        prev = f"s2_fusion_g1_s{seed}"
    # Hahner transfer on ptbreeze for both heads (+ selector D with the Hahner rows)
    hg = write_config("pp_h_g1_ptb", "Stage 2: Hahner smoke S2-S4 on ptbreeze with pp_g1_ptb", {"eval_scenarios!": HAHNER_SCEN})
    hc = write_config("pp_h_cal_ptb", "Stage 2: Hahner smoke S2-S4 on ptbreeze with pp_cal_ptb",
                      {**RUNS["pp_att_phys_cal"][1], "eval_scenarios!": HAHNER_SCEN})
    jobs += hahner_jobs("pp_h_g1_ptb", hg, "pp_g1_ptb") + hahner_jobs("pp_h_cal_ptb", hc, "pp_cal_ptb")
    new = []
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
