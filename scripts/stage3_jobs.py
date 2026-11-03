"""Queue the council handoff's "otherwise" branch (10/14; `docs/handoff-council-2026-10-14.md`): ids `s3_*`.

  python scripts/stage3_jobs.py [--list]          # append-only / idempotent like stage2_jobs.py

Gate: every root job waits for `queue/state/ok_stage3.done` (touched on Po-Lin's OK; ≈ 25 GPU-h).
A. `pp_g1_bdrop`: g1 on fold fifth with availability-conditioned camera dropout (augment.blind_dropout_camera =
   TAU_C 0.62: a training frame whose camera u_C is below it is fed with the camera absent), then the Hahner transfer,
   the selector D-v2 with the override's per-frame dump and its paired CIs.
B. third fold `shadyside.central` (12,394 frames): the caches it lacks as a test location (radar S1 / S4, camera
   S1 / S4 + quality, LiDAR S1 / S4 + Hahner, fold threshold, singles, cube statistics S1 / S4), `pp_g1_cen`
   (its own reference), Hahner, selector D-v2 + override CIs.
Two GPU slots (`queue/slots.json` gpus [0, 1]); the two trainings are chained, because one MemoryCache (≈ 36 GiB)
fits the pod's 60 GiB at a time; the cache / prediction jobs run on the second slot meanwhile.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.stage2_jobs as S2  # noqa: E402
from scripts.paper_jobs import HAHNER_LEVELS, HAHNER_SCEN, QUEUED, write_config  # noqa: E402
from scripts.sweep_jobs import GRT, ROOT  # noqa: E402

GATE = "ok_stage3"
CEN, CEN_FOLD = "outdoor/shadyside.central", "shadyside.central"
TAU_C = 0.62


def set_fold(fold: str, traces: list[str]) -> None:
    S2.FOLD, S2.PTB, S2.PTB_ARG = fold, traces, " ".join(traces)
    S2.RT_JSON = f"{ROOT}/results/sweep/radar_threshold_{fold}.json"


def rename(jobs: list[dict]) -> list[dict]:
    fix = lambda s: s.replace("s2_", "s3_").replace("_ptb", "_cen") if s.startswith("s2_") else s  # noqa: E731
    return [{**j, "id": fix(j["id"]), "after": [fix(a) for a in j["after"]]} for j in jobs]


def select_job(jid: str, run: str, cfg: str, hahner: str, trace: str, after: list[str]) -> dict:
    t = S2.tid(trace)
    pairs = (f"--pair sel_override_{run}_mean16 cr_{run}_mean16 --pair sel_override_{run}_night_s3 fusion_{run}_night_s3_CR "
             f"--pair sel_override_{run}_night_s3 R_t_clean_fov56 --pair sel_override_{run}_smoke_s3 fusion_{run}_smoke_s3_CR")
    cmd = (f"{GRT} eval/selector.py --v2 --dump --run {run} --config {cfg} --hahner {hahner} --trace {trace} && "
           f"{GRT} eval/bootstrap_ci.py --trace {trace} --name ci_override_{run}_{t} {pairs}")
    return {"id": jid, "kind": "cpu", "after": after, "cmd": cmd}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    f = ROOT / "queue/jobs.jsonl"
    queued = {json.loads(l)["id"]: json.loads(l) for l in f.read_text().splitlines() if l.strip()}
    QUEUED.update(queued)
    jobs = []
    # A. blind-dropout g1 on fifth
    set_fold("fifth", ["outdoor/fifth"])
    bd = write_config("pp_g1_bdrop", "Council handoff 10/14: avail_resid_g + availability-conditioned camera dropout (u_C < TAU_C -> camera absent)",
                      {"augment": {"blind_dropout_camera": TAU_C}})
    hb = write_config("pp_h_g1_bdrop", "Council handoff 10/14: Hahner smoke S2-S4 on fifth with pp_g1_bdrop",
                      {"augment": {"blind_dropout_camera": TAU_C}, "eval_scenarios!": HAHNER_SCEN})
    jobs += S2.fusion_jobs("pp_g1_bdrop", bd, "fifth", "avail_resid_g1", [GATE], [])
    jobs += S2.hahner_jobs("pp_h_g1_bdrop", hb, "pp_g1_bdrop")
    jobs.append(select_job("s3_select_bdrop", "pp_g1_bdrop", bd, "pp_h_g1_bdrop", "outdoor/fifth", ["s2_report_h_g1_bdrop", "s2_tables_g1_bdrop"]))
    # B. third fold shadyside.central
    set_fold(CEN_FOLD, [CEN])
    cj, need, singles = S2.cache_jobs()
    for j in cj:
        j["after"] = j["after"] + [GATE]
    jobs += cj
    cube = []
    for c in S2.CONDS_R:
        for l in S2.NEW_LEVELS:
            jobs.append({"id": f"s3_cube_cen_{c}_s{l}", "kind": "cpu", "after": [GATE],
                         "cmd": f"{GRT} bev/radar_cube_stats.py --variant {c}_s{l} --degrade {c}:{l} --traces {CEN} --workers 4"})
            cube.append(jobs[-1]["id"])
    g1 = write_config("pp_g1_cen", "Council handoff 10/14: the reference head avail_resid_g on fold shadyside.central (third fold, override CIs)", {})
    hc = write_config("pp_h_g1_cen", "Council handoff 10/14: Hahner smoke S2-S4 on shadyside.central with pp_g1_cen", {"eval_scenarios!": HAHNER_SCEN})
    jobs += S2.fusion_jobs("pp_g1_cen", g1, CEN_FOLD, "pp_g1_cen", [GATE, "s2_fusion_g1_bdrop"] + need, singles)
    jobs += S2.hahner_jobs("pp_h_g1_cen", hc, "pp_g1_cen")
    jobs.append(select_job("s3_select_cen", "pp_g1_cen", g1, "pp_h_g1_cen", CEN, ["s2_report_h_g1_cen", "s2_tables_g1_cen"] + cube))
    jobs = rename(jobs)
    assert len({j["id"] for j in jobs}) == len(jobs), "duplicate ids"
    ids = {j["id"] for j in jobs} | set(queued) | {GATE}
    for j in jobs:
        missing = [a for a in j["after"] if a not in ids]
        assert not missing, (j["id"], missing)
    new = []
    for j in jobs:
        if j["id"] in queued:
            if queued[j["id"]] == j:
                continue
            if any((ROOT / "queue/state" / f"{j['id']}.{s}").exists() for s in ("done", "failed", "running")):
                sys.exit(f"{j['id']} has started with a different command: give the changed job a new id")
        new.append(j)
    gpu_h = {"s3_fusion_g1_bdrop": 10, "s3_predict_h_g1_bdrop": 1, "s3_fusion_g1_cen": 10, "s3_predict_h_g1_cen": 1,
             "s3_tc_pred_cen": 1, "s3_rt_pick_cen": 0.3, "s3_single_outdoor_shadyside.central": 0.5}
    est = sum(gpu_h.get(j["id"], 0.2 if j["kind"] == "gpu" else 0) for j in jobs)
    for j in jobs:
        print(("new  " if j in new else "kept ") + f"{j['id']:42s} {j['kind']}  after {j['after']}")
    print(f"{len(jobs)} jobs, {len(new)} new, ≈ {est:.0f} GPU-h; gate = queue/state/{GATE}.done")
    if not args.list and new:
        with open(f, "a") as out:
            out.writelines(json.dumps(j) + "\n" for j in new)


if __name__ == "__main__":
    main()
