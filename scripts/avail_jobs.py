"""Queue the availability-aware fusion runs (plan 2026-10-03, Phase 1) and write their configs.

  python scripts/avail_jobs.py [--stage caches|all] [--list]

Appends jobs with ids `av_*` to <root>/queue/jobs.jsonl (same queue and runner as
scripts/sweep_jobs.py, which leaves `av_*` jobs alone). Idempotent: an unchanged job is not re-added.
Stages: av_lobs_* filtered LiDAR BEV + observability (CPU) ; av_cq_* camera quality (CPU) ;
av_eval_single (GPU) ; av_fusion_* = train -> validation thresholds -> predict (GPU, one at a time:
the pod has 60 GiB) ; av_table5_*, av_tables_* (CPU).
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.sweep_jobs import CONDS, GRT, LEVELS, PCDET, ROOT, TEST, TRAIN, TRAIN_LEVELS, tid  # noqa: E402

RUNS = (("avail_gated_v1", "avail_gated"), ("avail_unet_v1", "avail_unet"), ("avail_gated_gs_v1", "avail_gated_gs"))
jobs: list[dict] = []


def add(jid: str, kind: str, cmd: str, after: list[str] | None = None) -> str:
    jobs.append({"id": jid, "kind": kind, "after": after or [], "cmd": cmd})
    return jid


def lidar_variants(levels) -> str:
    return " ".join(["clean"] + [f"{c}:{l}" for c in CONDS if CONDS[c]["lidar"] != "clean" for l in levels])


def camera_variants(levels) -> str:
    return " ".join(["clean"] + [f"{c}:{l}" for c in CONDS for l in levels])


def write_configs() -> None:
    """configs/fusion/avail_{gated,unet}.yaml = the thresholded sweep's configs with filtered LiDAR
    variants (f_*), the availability inputs, the azimuth-mixing augmentation and two extra held-out
    scenarios with *local* / *double* failures."""
    for cfg_name, src in (("avail_gated", "sweep_tc_gated"), ("avail_unet", "sweep_tc")):
        cfg = yaml.safe_load(open(REPO / f"configs/fusion/{src}.yaml"))
        for key in ("scenarios", "eval_scenarios"):
            for spec in cfg[key].values():
                if spec["lidar"] != "full_dropout":
                    spec["lidar"] = "f_" + spec["lidar"]
        cfg["eval_scenarios"]["smokeplume_s4"] = {   # smoke S4 in a 60 deg sector, clear elsewhere
            "radar": "clean", "lidar": "f_clean", "camera": "tc_clean",
            "mix": {"lidar": "f_smoke_s4", "camera": "tc_smoke_s4", "sector_deg": 60}}
        cfg["eval_scenarios"]["night4_lsector3"] = {  # two sensors down at once
            "radar": "clean", "lidar": "f_mud_s3", "camera": "tc_night_s4"}
        cfg["inputs"] = "availability"
        cfg["augment"] = {"mix_p": 0.3, "sector_deg": [20, 150]}
        cfg["train"]["workers"] = 12  # azimuth mixing doubles the reads per sample (1.0 it/s with 8 workers)
        head = ("# Availability-aware fusion (written by scripts/avail_jobs.py; plan 2026-10-03, Phase 1).\n"
                "# LiDAR = filtered variants f_* with observability maps (bev/lidar_observability.py), camera\n"
                "# quality maps (bev/camera_quality.py), radar proxy; inputs and augmentation: fusion/dataset.py.\n"
                "# Levels 1 and 4, the smoke plume and the double failure are never trained on.\n")
        (REPO / f"configs/fusion/{cfg_name}.yaml").write_text(head + yaml.safe_dump(cfg, sort_keys=False))
        if cfg_name == "avail_gated":  # Tier 1: the same head with gate supervision (fusion/train.py::gate_loss)
            gs = dict(cfg, model=dict(cfg["model"], gate_weight=0.5, gate_tau=0.5, gate_pos=9.0))
            (REPO / "configs/fusion/avail_gated_gs.yaml").write_text(
                head + "# + gate supervision: weights pushed toward the expert that is right in each cell.\n"
                + yaml.safe_dump(gs, sort_keys=False))
            # 10/05: same head on the LiDAR filtered with the near-range coherence test (variants g_*)
            g = yaml.safe_load(yaml.safe_dump(cfg))
            for key in ("scenarios", "eval_scenarios"):
                for spec in g[key].values():
                    if spec["lidar"].startswith("f_"):
                        spec["lidar"] = "g_" + spec["lidar"][2:]
                    if "mix" in spec and spec["mix"]["lidar"].startswith("f_"):
                        spec["mix"]["lidar"] = "g_" + spec["mix"]["lidar"][2:]
            (REPO / "configs/fusion/avail_gated_g.yaml").write_text(
                head + "# + LiDAR variants g_* (filter with the near-range coherence test, configs/degradation.yaml).\n"
                + yaml.safe_dump(g, sort_keys=False))
            # 10/06: residual-on-radar head (fusion/model.py GatedFusion residual=True). radar_tau = the uint8
            # midpoint of radar alone's validation threshold: eval/radar_threshold.py export keeps uint8 > round(t*255)
            q = round(json.load(open(ROOT / "results/sweep/radar_threshold.json"))["chosen"] * 255)
            for name, src in (("avail_resid", cfg), ("avail_resid_g", g)):
                r = dict(src, model=dict(src["model"], residual=True, radar_tau=(q + 0.5) / 255))
                (REPO / f"configs/fusion/{name}.yaml").write_text(
                    head + f"# + residual on radar: experts correct GRT radar's own logit, gate can keep radar alone"
                    f" (radar_tau = ({q} + 0.5) / 255).\n" + yaml.safe_dump(r, sort_keys=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", default="all", choices=["caches", "all", "mask", "soft", "filter2", "resid"])
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    caches = []
    for t in TEST + TRAIN:
        levels = LEVELS if t in TEST else TRAIN_LEVELS
        caches.append(add(f"av_lobs_{tid(t)}", "cpu",
                          f"{GRT} bev/lidar_observability.py --trace {t} --variants {lidar_variants(levels)} --jobs 8"))
    for t in TEST + TRAIN:
        levels = LEVELS if t in TEST else TRAIN_LEVELS
        caches.append(add(f"av_cq_{tid(t)}", "cpu",
                          f"{GRT} bev/camera_quality.py --traces {t} --variants {camera_variants(levels)} --workers 8"))
    write_configs()
    if args.stage == "all":
        ev = add("av_eval_single", "gpu", f"{GRT} eval/sweep_eval.py single --trace {TEST[0]} --device cuda:0",
                 [f"av_lobs_{tid(TEST[0])}"])
        prev, prev_table = [], []
        for run, cfg in RUNS:
            common = (f"--run {run} --fold fifth --config configs/fusion/{cfg}.yaml "
                      f"--folds configs/fusion/folds_s4.yaml --device cuda:0")
            fu = add(f"av_fusion_{run}", "gpu",
                     f"{GRT} fusion/train.py {common} --resume --train-only && "
                     f"{GRT} fusion/pick_threshold.py --run {run} --fold fifth --config configs/fusion/{cfg}.yaml --write && "
                     f"{GRT} fusion/train.py {common} --predict-only --resume", caches + prev)
            prev = [fu]
            b = add(f"av_table5_{run}", "cpu",
                    f"{PCDET} eval/sweep_eval.py boxes --trace {TEST[0]} --run {run} --jobs 8", [fu, ev] + prev_table)
            prev_table = [b]
            ref = "avail_gated_v1" if run.endswith("gs_v1") else ("sweep_tc_gated_v1t" if "gated" in run else "sweep_tc_v1t")
            add(f"av_tables_{run}", "cpu",
                f"{GRT} eval/make_tables.py --run {run} --fold fifth --camera tc_ --radar t_ --lidar f_ && "
                + (f"{GRT} eval/weights_figure.py --run {run} --fold fifth && " if "gated" in run else "")
                + f"{GRT} eval/avail_report.py --run {run} --ref {ref}", [fu, ev, b])

    if args.stage == "mask":
        # hard availability mask on the trained gated head (fusion/pick_mask.py): copy of the run dir
        # avail_gated_v1 -> avail_gated_v1m (best.pt, thresholds.json), mask chosen on validation,
        # thresholds re-chosen with the mask active, held-out location predicted again
        run, cfg = "avail_gated_v1m", "avail_gated"
        common = (f"--run {run} --fold fifth --config configs/fusion/{cfg}.yaml "
                  f"--folds configs/fusion/folds_s4.yaml --device cuda:0")
        fu = add(f"av_fusion_{run}", "gpu",
                 f"{GRT} fusion/pick_mask.py --run {run} --fold fifth --config configs/fusion/{cfg}.yaml --write && "
                 f"{GRT} fusion/pick_threshold.py --run {run} --fold fifth --config configs/fusion/{cfg}.yaml --write && "
                 f"{GRT} fusion/train.py {common} --predict-only --resume", ["av_fusion_avail_gated_v1"])
        b = add(f"av_table5_{run}", "cpu", f"{PCDET} eval/sweep_eval.py boxes --trace {TEST[0]} --run {run} --jobs 8", [fu])
        add(f"av_tables_{run}", "cpu",
            f"{GRT} eval/make_tables.py --run {run} --fold fifth --camera tc_ --radar t_ --lidar f_ && "
            f"{GRT} eval/weights_figure.py --run {run} --fold fifth && "
            f"{GRT} eval/avail_report.py --run {run} --ref avail_gated_v1", [fu, b])
    if args.stage == "soft":
        # soft mask (2026-10-05): the hard mask of avail_gated_v1m, applied only where the gate's own weight for
        # the expert is below `gate_below` (fusion/model.py). Run dir avail_gated_v1s = copy of avail_gated_v1
        # (best.pt hard link, thresholds.json). Validation sweep first; the held-out prediction waits for
        # queue/state/ok_soft_predict.done (touched after Po-Lin's OK) and covers the scenarios the mask can change.
        run, cfg = "avail_gated_v1s", "avail_gated"
        common = (f"--run {run} --fold fifth --config configs/fusion/{cfg}.yaml "
                  f"--folds configs/fusion/folds_s4.yaml --device cuda:0")
        mk = add(f"av_mask_{run}", "gpu",
                 f"{GRT} fusion/pick_mask.py --run {run} --fold fifth --config configs/fusion/{cfg}.yaml "
                 f"--lidar-scenarios clean smoke_s3 lsector_s2 lsector_s3 mud_s2 --ground-floors 0 0.3 0.5 "
                 f"--reach-margins 0 3 --gate-below 0.2 0.35 0.5 1.0 --write", ["av_fusion_avail_gated_v1m"])
        scen = ("clean night_s3 night_s4 smoke_s3 smoke_s4 lsector_s1 lsector_s2 lsector_s3 lsector_s4 mud_s1 mud_s2 "
                "rain_s1 rain_s2 rain_s3 snow_s1 snow_s2 snow_s3 lidar_dropout smokeplume_s4 night4_lsector3")
        fu = add(f"av_fusion_{run}", "gpu",
                 f"{GRT} fusion/pick_threshold.py --run {run} --fold fifth --config configs/fusion/{cfg}.yaml --write && "
                 f"{GRT} fusion/train.py {common} --predict-only --resume --scenarios {scen}", [mk, "ok_soft_predict"])
        add(f"av_tables_{run}", "cpu",
            f"{GRT} eval/weights_figure.py --run {run} --fold fifth && "
            f"{GRT} eval/avail_report.py --run {run} --ref sweep_tc_gated_v1t", [fu])
    if args.stage == "filter2":
        # LiDAR filter with the near-range coherence test (configs/degradation.yaml lidar.filter.near,
        # 2026-10-05): caches g_* (CPU) and the L/g_* single-sensor scores. The gated head
        # was followed by a non-residual retrain on g_*; replaced by stage `resid` (plan 2026-10-06).
        g_caches = []
        for t in TEST + TRAIN:
            levels = LEVELS if t in TEST else TRAIN_LEVELS
            g_caches.append(add(f"av_gobs_{tid(t)}", "cpu",
                                f"{GRT} bev/lidar_observability.py --trace {t} --prefix g_ "
                                f"--variants {lidar_variants(levels)} --jobs 8"))
        add("av_eval_single_g", "gpu", f"{GRT} eval/sweep_eval.py single --trace {TEST[0]} --device cuda:0",
            [f"av_gobs_{tid(TEST[0])}"])
    if args.stage == "resid":
        # residual-on-radar gated head (plan 2026-10-06): run A on f_* (vs avail_gated_v1: the residual), run B
        # on g_* (vs A: the new filter). One fusion run at a time (B waits for A). Thresholds on validation
        # with a grid that includes logit > 0 = radar alone's own threshold.
        thr = "2 1 0 -1 -2 -3 -4 -5 -6"
        for run, cfg, extra in (("avail_resid_v1", "avail_resid", []),
                                ("avail_resid_g1", "avail_resid_g", [f"av_gobs_{tid(t)}" for t in TEST + TRAIN])):
            common = (f"--run {run} --fold fifth --config configs/fusion/{cfg}.yaml "
                      f"--folds configs/fusion/folds_s4.yaml --device cuda:0")
            fu = add(f"av_fusion_{run}", "gpu",
                     f"{GRT} fusion/train.py {common} --resume --train-only && "
                     f"{GRT} fusion/pick_threshold.py --run {run} --fold fifth --config configs/fusion/{cfg}.yaml "
                     f"--thresholds {thr} --write && "
                     f"{GRT} fusion/train.py {common} --predict-only --resume", extra)
            # A and B run side by side (10/06): A's predict needs ~3 GiB RAM, B's training cache ~32 GiB
            lid = "g_" if cfg.endswith("_g") else "f_"
            single = ["av_eval_single_g"] if lid == "g_" else []
            add(f"av_tables_{run}", "cpu",
                f"{GRT} eval/make_tables.py --run {run} --fold fifth --camera tc_ --radar t_ --lidar {lid} && "
                f"{GRT} eval/weights_figure.py --run {run} --fold fifth && "
                f"{GRT} eval/avail_report.py --run {run} --ref avail_gated_v1", [fu] + single)
            add(f"av_table5_{run}", "cpu", f"{PCDET} eval/sweep_eval.py boxes --trace {TEST[0]} --run {run} --jobs 8",
                [fu, f"av_tables_{run}"])
    f = ROOT / "queue/jobs.jsonl"
    old = {}
    for line in f.read_text().splitlines() if f.exists() else []:
        if line.strip():
            j = json.loads(line)
            old[j["id"]] = j
    new = [j for j in jobs if old.get(j["id"]) != j]
    with open(f, "a") as out:
        for j in new:
            out.write(json.dumps(j) + "\n")
    print(f"{len(jobs)} availability jobs; {len(new)} new or changed")
    if args.list:
        for j in jobs:
            print(j["kind"], j["id"], "<-", j["after"])


if __name__ == "__main__":
    main()
