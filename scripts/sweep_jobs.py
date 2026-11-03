"""Queue the whole degradation sweep (fold = fifth) and write configs/fusion/sweep.yaml.

  python scripts/sweep_jobs.py            # append jobs to <root>/queue/jobs.jsonl (idempotent)

Stages (ids): c_depth_* camera depth (GPU) -> c_bev_* camera BEV (CPU, after `calib`) ;
r_* radar BEV of degraded I/Q (GPU) ; l_* LiDAR BEV (CPU) ; eval_single (GPU) ; fusion (GPU) ;
table5, tables (CPU). Test trace: every condition x level 1-4. Training traces: levels in
`train_levels` only; degraded camera depth there is computed on every 4th frame of the subset
(valid.npy), the other frames train without the camera.
`calib` is marked done by hand (scripts/mark_done.sh) once configs/calibration/camera_lidar.yaml
is final, so that no camera BEV is built with extrinsics that are about to change.
"""
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from iq1m_paths import SWEEP_DATA, env_python  # noqa: E402

ROOT = SWEEP_DATA  # the queue's data root (not iq1m_paths.ROOT, the project root)
GRT = str(env_python("grt"))
DEPTH = str(env_python("depth"))
PCDET = str(env_python("pcdet"))
TEST = ["outdoor/fifth"]
TRAIN = ["outdoor/shadyside.central", "outdoor/shadyside.west", "bike/ptbreeze.out",
         "bike/ptbreeze.back", "bike/edgewood.out", "bike/edgewood.back"]
CFG = yaml.safe_load(open(REPO / "configs/degradation.yaml"))
LEVELS, TRAIN_LEVELS, CONDS = CFG["levels"], CFG["train_levels"], CFG["conditions"]
FOV = "--az-min -55.9 --az-max 56.3"
# 2026-09-30 (Po-Lin): the zero-shot camera (Depth Pro) stays only as a single-sensor comparison
# on the test trace. Its degraded variants on the training traces and the two fusion runs built
# on it (23 GPU-h) are dropped; set to True to bring them back.
ZERO_SHOT_FUSION = False
jobs: list[dict] = []


def tid(t: str) -> str:
    return t.replace("/", "_")


def add(jid: str, kind: str, cmd: str, after: list[str] | None = None) -> str:
    jobs.append({"id": jid, "kind": kind, "after": after or [], "cmd": cmd})
    return jid


def variant(cond: str, sensor: str, level: int) -> str:
    return "clean" if CONDS[cond][sensor] == "clean" else f"{cond}_s{level}"


def main() -> None:
    fusion_needs, single = [], []
    # ---- clean camera: depth (train traces queued first; fifth comes from the full cache) + BEV
    for t in TRAIN:
        add(f"c_depth_clean_{tid(t)}", "gpu", f"{DEPTH} bev/camera_depth.py --traces {t} --name clean --gpus 0")
    for t in TEST + TRAIN:
        dep = ["calib"] + ([f"c_depth_clean_{tid(t)}"] if t in TRAIN else [])
        fusion_needs.append(add(f"c_bev_clean_{tid(t)}", "cpu",
                                f"{DEPTH} bev/camera_to_bev.py --traces {t} --model clean --name clean", dep))
    # ---- radar, test trace: short jobs, first in the GPU queue
    for cond in CONDS:
        if CONDS[cond]["radar"] == "clean":
            continue
        for l in LEVELS:
            fusion_needs.append(add(
                f"r_{cond}_s{l}_{tid(TEST[0])}", "gpu",
                f"{GRT} bev/grt_to_bev.py --variant {cond}_s{l} --degrade {cond}:{l} --traces {TEST[0]} "
                f"--device cuda:0 --workers 8"))
    # ---- LiDAR (CPU). mud = sector occlusion; mud_s1 / mud_s2 are the existing sector30 / sector60
    for cond in CONDS:
        if CONDS[cond]["lidar"] == "clean":
            continue
        for l in LEVELS:
            traces = TEST + (TRAIN if l in TRAIN_LEVELS else [])
            fusion_needs.append(add(
                f"l_{cond}_s{l}", "cpu",
                f"{GRT} bev/export_lidar_bev.py --variant {cond}_s{l} --degrade {cond}:{l} "
                f"--traces {' '.join(traces)} --workers 8"))
    # ---- camera, test trace: every condition x level
    for l in LEVELS:
        for cond in CONDS:
            t = TEST[0]
            d = add(f"c_depth_{cond}_s{l}_{tid(t)}", "gpu",
                    f"{DEPTH} bev/camera_depth.py --traces {t} --name {cond}_s{l} --degrade {cond}:{l} --gpus 0")
            fusion_needs.append(add(
                f"c_bev_{cond}_s{l}_{tid(t)}", "cpu",
                f"{DEPTH} bev/camera_to_bev.py --traces {t} --model {cond}_s{l} --name {cond}_s{l}",
                [d, "calib", f"c_bev_clean_{tid(t)}"]))
    # ---- radar + camera, training traces, training levels
    for l in TRAIN_LEVELS:
        for cond in CONDS:
            if CONDS[cond]["radar"] != "clean":
                fusion_needs.append(add(
                    f"r_{cond}_s{l}_train", "gpu",
                    f"{GRT} bev/grt_to_bev.py --variant {cond}_s{l} --degrade {cond}:{l} "
                    f"--traces {' '.join(TRAIN)} --device cuda:0 --workers 8"))
    for l in TRAIN_LEVELS if ZERO_SHOT_FUSION else []:
        for cond in CONDS:
            for t in TRAIN:
                d = add(f"c_depth_{cond}_s{l}_{tid(t)}", "gpu",
                        f"{DEPTH} bev/camera_depth.py --traces {t} --name {cond}_s{l} --degrade {cond}:{l} "
                        f"--valid-stride 4 --gpus 0", [f"c_depth_clean_{tid(t)}"])
                fusion_needs.append(add(
                    f"c_bev_{cond}_s{l}_{tid(t)}", "cpu",
                    f"{DEPTH} bev/camera_to_bev.py --traces {t} --model {cond}_s{l} --name {cond}_s{l}",
                    [d, "calib", f"c_bev_clean_{tid(t)}"]))
    # ---- single-sensor Chamfer on the test trace, every variant that exists
    single = [j["id"] for j in jobs if j["id"].endswith(tid(TEST[0])) and j["id"][:2] in ("r_", "c_")
              and "depth" not in j["id"]] + [j["id"] for j in jobs if j["id"].startswith("l_")]
    ev = add("eval_single", "gpu", f"{GRT} eval/sweep_eval.py single --trace {TEST[0]} --device cuda:0", single)
    if ZERO_SHOT_FUSION:
        # ---- fusion head: train on the training traces, predict + score every scenario on fifth
        # fusion runs hold ~25 GiB each and the pod allows 60 GiB: strictly one after the other
        # (trained-camera runs first; see the chain below)
        fu = add("fusion", "gpu",
                 f"{GRT} fusion/train.py --run sweep_v1 --fold fifth --config configs/fusion/sweep.yaml "
                 f"--folds configs/fusion/folds_s4.yaml --device cuda:0 --resume",
                 fusion_needs + ["fusion_sweep_tc_gated_v1"])
        # the gated head (explicit per-cell sensor weights) on exactly the same data
        fg = add("fusion_gated", "gpu",
                 f"{GRT} fusion/train.py --run sweep_gated_v1 --fold fifth --config configs/fusion/sweep_gated.yaml "
                 f"--folds configs/fusion/folds_s4.yaml --device cuda:0 --resume", fusion_needs + [fu])
        # ---- Table 5: object recall of every variant on fifth; tables + figures
        t5 = add("table5", "cpu", f"{PCDET} eval/sweep_eval.py boxes --trace {TEST[0]} --run sweep_v1",
                 [fu, ev, "table5_sweep_tc_gated_v1"])  # one writer of boxes_<trace>.json at a time
        t5g = add("table5_gated", "cpu", f"{PCDET} eval/sweep_eval.py boxes --trace {TEST[0]} --run sweep_gated_v1",
                  [fg, t5])
        add("tables", "cpu", f"{GRT} eval/make_tables.py --run sweep_v1 --fold fifth && "
            f"{GRT} augment/preview.py bev --trace {TEST[0]} --row 10450", [fu, ev, t5])
        add("tables_gated", "cpu", f"{GRT} eval/make_tables.py --run sweep_gated_v1 --fold fifth && "
            f"{GRT} eval/weights_figure.py --run sweep_gated_v1 --fold fifth", [fg, ev, t5g])

    # ---- trained camera model (camnet): GT + frames of GRT's train traces, training, prediction
    grt_train = [f"{sp}/{t}" for sp in ("outdoor", "bike") for t in yaml.safe_load(
        open(REPO / f"GRT/nrdk/grt/config/traces/{sp}.yaml"))["train"][sp]]
    frames = []
    for c0 in range(0, len(grt_train), 6):
        chunk = " ".join(grt_train[c0:c0 + 6])
        g = add(f"l_gt_grttrain_{c0 // 6 + 1}", "cpu",
                f"{GRT} bev/export_lidar_bev.py --variant clean --traces {chunk} --workers 8")
        frames.append(add(f"x_frames_train_{c0 // 6 + 1}", "cpu",
                          f"{GRT} camnet/extract_frames.py --kind cyl --every 2 --traces {chunk} --jobs 4", [g]))
    held = [add(f"x_frames_{tid(t)}", "cpu",
                f"{GRT} camnet/extract_frames.py --kind pinhole --traces {t} --jobs 4") for t in TEST + TRAIN]
    tc0 = add("tc_train", "gpu", f"{GRT} camnet/train.py --run tc_v1 --device cuda:0 --resume", frames)
    tc = add("tc_threshold", "gpu", f"{GRT} camnet/pick_threshold.py --run tc_v1 --device cuda:0", [tc0])
    all_variants = " ".join(["clean"] + [f"{c}:{l}" for l in LEVELS for c in CONDS])
    train_variants = " ".join(["clean"] + [f"{c}:{l}" for l in TRAIN_LEVELS for c in CONDS])
    tc_needs = [add(f"tc_pred_{tid(TEST[0])}", "gpu",
                    f"{GRT} camnet/predict.py --run tc_v1 --traces {TEST[0]} --variants {all_variants} --device cuda:0",
                    [tc, held[0]])]
    for k, t in enumerate(TRAIN):
        tc_needs.append(add(f"tc_pred_{tid(t)}", "gpu",
                            f"{GRT} camnet/predict.py --run tc_v1 --traces {t} --variants {train_variants} "
                            f"--device cuda:0", [tc, held[k + 1], f"c_depth_clean_{tid(t)}"]))
    rl = [j for j in fusion_needs if j[:2] in ("r_", "l_")]
    # scores whatever exists (all trained-camera variants now; the zero-shot ones join via eval_single)
    ev2 = add("eval_single_tc", "gpu", f"{GRT} eval/sweep_eval.py single --trace {TEST[0]} --device cuda:0",
              [tc_needs[0]] + [x for x in rl if x.endswith(tid(TEST[0])) or x.startswith("l_")])
    prev, prev_table = [], []
    for run, cfgname in (("sweep_tc_v1", "sweep_tc"), ("sweep_tc_gated_v1", "sweep_tc_gated")):
        f2 = add(f"fusion_{run}", "gpu",
                 f"{GRT} fusion/train.py --run {run} --fold fifth --config configs/fusion/{cfgname}.yaml "
                 f"--folds configs/fusion/folds_s4.yaml --device cuda:0 --resume", tc_needs + rl + prev)
        prev = [f2]
        b2 = add(f"table5_{run}", "cpu", f"{PCDET} eval/sweep_eval.py boxes --trace {TEST[0]} --run {run}",
                 [f2, ev2] + prev_table)
        prev_table = [b2]
        add(f"tables_{run}", "cpu", f"{GRT} eval/make_tables.py --run {run} --fold fifth --camera tc_"
            + (f" && {GRT} eval/weights_figure.py --run {run} --fold fifth" if "gated" in run else
               f" && {GRT} augment/preview.py bev --trace {TEST[0]} --row 10450"), [f2, ev2, b2])

    # ---- fusion config
    scen, ev_scen = {"clean": {"radar": "clean", "lidar": "clean", "camera": "clean"},
                     "lidar_dropout": {"radar": "clean", "lidar": "full_dropout", "camera": "clean"}}, {}
    for cond in CONDS:
        for l in LEVELS:
            spec = {s: variant(cond, s, l) for s in ("radar", "lidar", "camera")}
            (scen if l in TRAIN_LEVELS else ev_scen)[f"{cond}_s{l}"] = spec
    for l in LEVELS:  # LiDAR-only failure (Table 3's sector row): mud on the LiDAR window only
        (scen if l in TRAIN_LEVELS else ev_scen)[f"lsector_s{l}"] = {
            "radar": "clean", "lidar": f"mud_s{l}", "camera": "clean"}
    cfg = {"cache": None, "scenarios": scen, "eval_scenarios": ev_scen,
           # modes CLR, CR, LR, CL, R: every sensor can be removed once (modality ablation)
           "predict_drops": [[], ["lidar"], ["camera"], ["radar"], ["camera", "lidar"]],
           "modality_dropout": {"lidar": 0.5, "camera": 0.3, "radar": 0.15},
           "model": {"base_channels": 16, "depth": 4},
           "train": {"steps": 12000, "batch": 16, "lr": 1.0e-3, "weight_decay": 1.0e-4,
                     "val_every": 1000, "val_frames": 1000, "patience": 5, "workers": 8, "seed": 0}}
    head = ("# Fusion head for the degradation sweep (written by scripts/sweep_jobs.py; data root from\n"
            "# IQ1M_DATA). `scenarios` are trained on (levels 2-3); `eval_scenarios` (levels 1 and 4) are\n"
            "# only predicted on the held-out location. Variant names: <condition>_s<level>, see\n"
            "# configs/degradation.yaml. lsector_* = mud on the LiDAR window only (sector occlusion).\n")
    (REPO / "configs/fusion/sweep.yaml").write_text(head + yaml.safe_dump(cfg, sort_keys=False))
    cfg["model"] = {"type": "gated", "base_channels": 16, "depth": 4, "expert_channels": 12,
                    "expert_depth": 3, "aux_weight": 0.3}
    (REPO / "configs/fusion/sweep_gated.yaml").write_text(
        head + "# Gated head: one expert per sensor + explicit per-cell weights (fusion/model.py).\n"
        + yaml.safe_dump(cfg, sort_keys=False))
    # the same two heads with the trained camera model's BEV (camera variants tc_*)
    for name, model in (("sweep_tc", {"base_channels": 16, "depth": 4}), ("sweep_tc_gated", cfg["model"])):
        c2 = dict(cfg, model=model)
        for key in ("scenarios", "eval_scenarios"):
            c2[key] = {k: dict(v, camera="tc_" + v["camera"]) for k, v in cfg[key].items()}
        (REPO / f"configs/fusion/{name}.yaml").write_text(
            head + "# Camera = trained model (camnet, run tc_v1), variants tc_<condition>_s<level>.\n"
            + yaml.safe_dump(c2, sort_keys=False))

    # ---- write the queue in priority order (the runner starts runnable jobs in file order):
    # cheap prerequisites first, then the trained camera model and its fusion runs (hours of
    # results for minutes of GPU), then the zero-shot camera variants (the expensive part)
    def prio(jid: str) -> int:
        if jid.startswith(("tc_train", "tc_threshold")):
            return -1  # the camera model first: everything of the trained-C line waits for it
        if jid.startswith(("c_depth_clean", "c_bev_clean", "l_gt_", "x_frames", "l_")) or (
                jid.startswith("r_") and jid.endswith(tid(TEST[0]))):
            return 0
        if jid.startswith(("tc_", "eval_single")) or jid.endswith("_train") and jid.startswith("r_"):
            return 1
        if "sweep_tc" in jid:
            return 2
        if jid.endswith(tid(TEST[0])):
            return 3
        if jid.startswith(("c_depth", "c_bev")):
            return 4
        return 5
    f = ROOT / "queue/jobs.jsonl"
    old = {}
    if f.exists():
        for line in f.read_text().splitlines():
            if line.strip():
                j = json.loads(line)
                old[j["id"]] = j
    new = [j for j in jobs if old.get(j["id"]) != j]
    ordered = sorted(jobs, key=lambda j: prio(j["id"]))
    keep = [j for i, j in old.items() if i.startswith(("av_", "pp_"))]  # owned by scripts/avail_jobs.py / paper jobs
    dropped = [i for i in old if i not in {x["id"] for x in jobs} and not i.startswith(("av_", "pp_"))]  # no longer generated
    if dropped:
        print(f"removed {len(dropped)} jobs from the queue, e.g. {dropped[:4]}")
    tmp = f.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(j) + "\n" for j in ordered + keep))
    tmp.replace(f)
    gpu = sum(1 for j in jobs if j["kind"] == "gpu")
    print(f"{len(jobs)} jobs ({gpu} gpu, {len(jobs) - gpu} cpu); {len(new)} new or changed")
    if "--list" in sys.argv:
        for j in jobs:
            print(j["kind"], j["id"], "<-", j["after"])


if __name__ == "__main__":
    main()
