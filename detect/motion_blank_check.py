"""B15 blank-image control for the v5 motion labels (main's brief 11/13, Po-Lin approved; cap 10 USD): do the Claude motion labels read the images, or priors?

About 100 items of the Claude pass (seeded, stratified, VRU-heavy; the 200 audit items are excluded, so Yihao's sheet stays blind) are asked again with the SAME request
(rubric, ten examples, prompt text, effort) to both models, with one change per arm:

  cam_blank   the camera crops are replaced by a mid-grey image of the same size (the BEV map stays)
  both_blank  the camera crops and the BEV map are both mid-grey: nothing but the rubric and the ten examples is left (the pure-priors arm)
  retest      no change: a second answer from the same model with the real images (the ceiling: how well two image-based answers of one model agree)

The pre-registration (docs/designs/motion-rubric/blank_check_prereg.md) fixes the measure and the reading before any call. No radar, no Doppler, no automatic speed anywhere.
Nothing here touches claude.json, consensus.json or the audit sheet; everything is under $IQ1M_DATA/labels/motion_v5/blank_check/.

  sample   seeded stratified sample -> blank_check/sample.json (+ the tracked copy docs/designs/motion-rubric/blank_check_sample.json)
  blanks   the grey images of the sampled items (cv2: run in envs/grt)
  submit   --arm A: one Message Batch per model; refuses above the cap
  collect  poll, parse, write answers.json and usage.jsonl
  cost     spent on this check and in total
  report   agreement, kappa, the reading -> blank_check/report.md

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 envs/grt/bin/python detect/motion_blank_check.py sample      (then blanks)
  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 envs/claudeapi/bin/python detect/motion_blank_check.py submit --arm cam_blank   (then collect, report)
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from detect import motion_pass as MP  # noqa: E402

OUT = MP.OUTD / "blank_check"
BLANK = OUT / "blank"
TRACKED_SAMPLE = REPO / "docs/designs/motion-rubric/blank_check_sample.json"
SEED = 15
CAP_USD = 10.0                                                # this check only (main, 11/13); the motion budget as a whole stays at MP.CAP_USD
GREY = 128
ARMS = {"cam_blank": ("cam",), "both_blank": ("cam", "bev"), "retest": ()}
MEDIA = {"cam": ("jpg", "image/jpeg"), "bev": ("png", "image/png")}
LABELS = ("moving", "stopped", "unsure", "ignore", "?")
# stratum -> items. VRU-heavy (the whole pool is 1/3 VRU); the 200 audit items are out of the pool before the draw.
ALLOC = {("vru", "moving"): 18, ("vru", "stopped"): 18, ("vru", "unsure_agree"): 12, ("vru", "unsure_disagree"): 12,
         ("vehicle", "moving"): 10, ("vehicle", "stopped"): 10, ("vehicle", "unsure_agree"): 10, ("vehicle", "unsure_disagree"): 10}
# the reading, pre-registered (ASSUMED thresholds: no measurement behind them)
RHO_PRIORS, RHO_IMAGES, KAPPA_REF_MIN = 0.75, 0.40, 0.40
N_BOOT = 2000


def skey(group: str, stratum: str) -> str:
    return f"{group}/{stratum}"


def stratum_of(rec: dict) -> str:
    return "unsure_disagree" if rec["label"] == "unsure" and rec["disagree"] else "unsure_agree" if rec["label"] == "unsure" else rec["label"]


# ---------------------------------------------------------------- sample

def draw(consensus: dict, audit_ids: set, unavailable: set, seed: int = SEED, alloc: dict = ALLOC) -> dict:
    """Items with both models' answers and consensus moving / stopped / unsure, not an audit item, not a gold item; a seeded draw per stratum."""
    pool = {}
    for i, r in consensus.items():
        if r["label"] not in ("moving", "stopped", "unsure") or i in audit_ids or i in unavailable or i.startswith("g"):
            continue
        pool.setdefault(skey(r["group"], stratum_of(r)), []).append(i)
    rng = np.random.default_rng(seed)
    items, sizes = {}, {}
    for (g, s), n in alloc.items():
        ids = sorted(pool.get(skey(g, s), []))
        if len(ids) < n:
            raise SystemExit(f"stratum {g}/{s} has {len(ids)} items, wanted {n}")
        sizes[skey(g, s)] = len(ids)
        for i in sorted(rng.choice(ids, n, replace=False).tolist()):
            items[i] = {"group": g, "stratum": s, "n_pool": len(ids)}
    assert not (set(items) & audit_ids)
    return {"seed": seed, "alloc": {skey(*k): v for k, v in alloc.items()}, "pool": sizes, "items": items}


def cmd_sample(a) -> None:
    if (OUT / "sample.json").exists() and not a.force:
        raise SystemExit("sample.json exists; pass --force to redraw (the pre-registered sample would change)")
    cons = json.load(open(MP.OUTD / "consensus.json"))
    audit = set(json.load(open(MP.OUTD / "sheet/audit_key.json"))["items"])
    missing = set(MP.load_json(MP.OUTD / "render_missing.json", [])) | {i for i in cons if not (MP.IMG / f"{i}_bev.png").exists()}
    s = draw(cons, audit, missing)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample.json").write_text(json.dumps(s))
    TRACKED_SAMPLE.write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    print(len(s["items"]), "items;", s["alloc"], "from pools", s["pool"])


def load_sample() -> dict:
    return json.load(open(OUT / "sample.json"))


def cmd_blanks(a) -> None:
    import cv2
    BLANK.mkdir(parents=True, exist_ok=True)
    for i in load_sample()["items"]:
        for k, (ext, _) in MEDIA.items():
            src = cv2.imread(str(MP.IMG / f"{i}_{k}.{ext}"))
            assert src is not None, f"{i} {k}"
            grey = np.full(src.shape, GREY, np.uint8)
            cv2.imwrite(str(BLANK / f"{i}_{k}.{ext}"), grey, [cv2.IMWRITE_JPEG_QUALITY, 90] if k == "cam" else [])
            assert cv2.imread(str(BLANK / f"{i}_{k}.{ext}")).shape == src.shape
    print(len(load_sample()["items"]), "items: grey images (", GREY, ") of the same size in", BLANK)


# ---------------------------------------------------------------- the requests

def blank_request(cid: str, files: dict, model: str, arm: str, blank_dir: Path = BLANK) -> dict:
    """The pass's own request() for this item and model, with the camera crops and/or the BEV map swapped for the grey image of the same size. Nothing else differs."""
    r = MP.request(cid, files, model)
    content = r["params"]["messages"][0]["content"]
    assert content[-1]["type"] == "image" and content[-3]["type"] == "image" and content[-2]["text"] == "Top-down map:", "the item's image blocks are not where expected"
    for pos, k in ((-3, "cam"), (-1, "bev")):
        if k in ARMS[arm]:
            ext, media = MEDIA[k]
            content[pos] = MP.b64_block(blank_dir / f"{cid}_{k}.{ext}", media)
    r["custom_id"] = f"{arm}__{cid}"
    return r


def spent_here() -> float:
    f = OUT / "usage.jsonl"
    return sum(MP.usd(d["model"], d["in"], d["out"], d["cr"], d["cw"]) for d in map(json.loads, f.read_text().splitlines())) if f.exists() else 0.0


def projection(model: str, ids: list) -> float:
    """USD for one arm of this model: the sampled items' own usage in the pass (same prompt, same image sizes) x 1.15, plus two cache writes of the prefix (the pass's cold 100-item
    probe batches wrote it once). The gate is checked again before each arm against what has really been spent."""
    use = [v["usage"] for i, v in MP.load_json(MP.mdir(model) / "claude.json", {}).items() if i in ids and "usage" in v]
    assert len(use) == len(ids), f"{model}: usage missing for {len(ids) - len(use)} sampled items"
    prefix = int(np.median([u["cr"] + u["cw"] for u in use]))
    return 1.15 * sum(MP.usd(model, u["in"], u["out"], u["cr"], u["cw"]) for u in use) + MP.usd(model, 0, 0, 0, 2 * prefix)


def cmd_submit(a) -> None:
    every = list(load_sample()["items"])
    subs = MP.load_json(OUT / "submitted.json", [])
    models = a.models.split(",")
    have = MP.load_json(OUT / "answers.json", {})
    todo = {}
    for m in models:
        if a.retry:                                               # requests of a collected batch that errored: ask only those again
            todo[m] = [i for i in every if i not in have.get(m, {}).get(a.arm, {})]
        elif any(s["arm"] == a.arm and s["model"] == m for s in subs):
            raise SystemExit(f"{a.arm} / {m} is already submitted")
        else:
            todo[m] = every
    cap = min(a.cap, CAP_USD)
    proj = {m: projection(m, every) * len(todo[m]) / len(every) for m in models}
    total = MP.spent() + spent_here() + sum(proj.values())
    ids = every
    print({m: round(v, 2) for m, v in proj.items()}, f"USD projected for {a.arm}; spent on this check {spent_here():.2f}; whole motion budget would be {total:.2f} of {MP.CAP_USD:.0f}", flush=True)
    if spent_here() + sum(proj.values()) > cap or total > MP.CAP_USD:
        raise SystemExit(f"above the cap ({cap:.0f} USD for this check, {MP.CAP_USD:.0f} for the motion work); not submitting")
    cl = MP.client()
    files = MP.example_files(cl)
    cl.files.retrieve_metadata(next(iter(files.values())))        # the Files API examples must still exist (a missing one would fail every request)
    for m in models:
        if not todo[m]:
            continue
        b = cl.messages.batches.create(requests=[blank_request(i, files, m, a.arm) for i in todo[m]])
        subs.append({"batch_id": b.id, "model": m, "arm": a.arm, "ids": todo[m], "collected": False})
        (OUT / "submitted.json").write_text(json.dumps(subs))
        print("batch", b.id, m, a.arm, len(todo[m]), "requests", flush=True)
    print("SUBMITTED", a.arm)


def cmd_collect(a) -> None:
    import time
    from detect.motion_rubric import parse_answer
    cl = MP.client()
    subs = MP.load_json(OUT / "submitted.json", [])
    ans = MP.load_json(OUT / "answers.json", {})
    for s in subs:
        if s["collected"]:
            continue
        while True:
            b = cl.messages.batches.retrieve(s["batch_id"])
            if b.processing_status == "ended":
                break
            print(s["model"], s["arm"], s["batch_id"], b.request_counts, flush=True)
            time.sleep(a.poll)
        tot, errs = {"in": 0, "out": 0, "cr": 0, "cw": 0}, 0
        d = ans.setdefault(s["model"], {}).setdefault(s["arm"], {})
        (OUT / "raw" / s["model"] / s["arm"]).mkdir(parents=True, exist_ok=True)
        for r in cl.messages.batches.results(s["batch_id"]):
            if r.result.type != "succeeded":
                errs += 1
                continue
            m = r.result.message
            text = "\n".join(x.text for x in m.content if x.type == "text")
            iid = r.custom_id.split("__", 1)[1]
            (OUT / "raw" / s["model"] / s["arm"] / f"{iid}.txt").write_text(text)
            u = m.usage
            use = {"in": u.input_tokens, "out": u.output_tokens, "cr": getattr(u, "cache_read_input_tokens", 0) or 0, "cw": getattr(u, "cache_creation_input_tokens", 0) or 0}
            d[iid] = {**parse_answer(text), "usage": use}
            for k in tot:
                tot[k] += use[k]
        with open(OUT / "usage.jsonl", "a") as f:
            f.write(json.dumps({"batch": s["batch_id"], "model": s["model"], "arm": s["arm"], "requests": len(s["ids"]), "errors": errs, **tot}) + "\n")
        s["collected"] = True
        (OUT / "submitted.json").write_text(json.dumps(subs))
        (OUT / "answers.json").write_text(json.dumps(ans))
        print(f"{s['model']} {s['arm']}: {len(d)} answers, {errs} errors, ${MP.usd(s['model'], tot['in'], tot['out'], tot['cr'], tot['cw']):.2f}", flush=True)
    print(f"COLLECTED; spent on this check ${spent_here():.2f} of {CAP_USD:.0f}; motion budget in total ${MP.spent() + spent_here():.2f} of {MP.CAP_USD:.0f}")


def cmd_cost(a) -> None:
    f = OUT / "usage.jsonl"
    for d in map(json.loads, f.read_text().splitlines() if f.exists() else []):
        print(d["model"], d["arm"], d["requests"], "req", d["errors"], "err", f"in {d['in']} out {d['out']} cache_read {d['cr']} cache_write {d['cw']}",
              f"${MP.usd(d['model'], d['in'], d['out'], d['cr'], d['cw']):.2f}")
    print(f"this check ${spent_here():.2f} of {CAP_USD:.0f}; motion budget ${MP.spent() + spent_here():.2f} of {MP.CAP_USD:.0f}")


# ---------------------------------------------------------------- statistics

def wstats(x: np.ndarray, o: np.ndarray, w: np.ndarray) -> tuple:
    """Weighted agreement a, the agreement expected if x and o were independent (from their weighted marginals) e, and Cohen's kappa."""
    w = w / w.sum()
    a = float((w * (x == o)).sum())
    e = sum(float((w * (x == c)).sum()) * float((w * (o == c)).sum()) for c in LABELS)
    return a, e, ((a - e) / (1 - e) if e < 1 else float("nan"))


def rho(k_blank: float, k_ref: float) -> float:
    return k_blank / k_ref if k_ref > 0 else float("nan")


def reading(r: float, k_ref: float, lo: float, hi: float) -> str:
    """The pre-registered reading of one model on the both-blank arm: rho = kappa(blank vs original) / kappa(retest vs original)."""
    if not k_ref >= KAPPA_REF_MIN:
        return f"NO VERDICT (retest kappa {k_ref:.2f} < {KAPPA_REF_MIN}: the images' own answers are not reproducible enough)"
    v = "PRIORS" if r >= RHO_PRIORS else "IMAGES" if r <= RHO_IMAGES else "MIXED"
    edge = [t for t in (RHO_PRIORS, RHO_IMAGES) if lo < t < hi]
    return v + (f" (borderline: the 95 % interval crosses {', '.join(str(t) for t in edge)})" if edge else "")


def arrays(sample: dict, ans: dict, orig: dict) -> dict:
    """Per model: ids with an original answer and an answer in every arm, as arrays. w = 1 (the sample as drawn: balanced over the three labels, VRU-heavy; the primary measure);
    wpop = N_pool / n_sample of the stratum (the pass's unknown boxes; secondary)."""
    out = {}
    n_in = {}
    for v in sample["items"].values():
        n_in[(v["group"], v["stratum"])] = n_in.get((v["group"], v["stratum"]), 0) + 1
    for m in orig:
        ids = [i for i in sample["items"] if i in orig[m] and all(i in ans.get(m, {}).get(arm, {}) for arm in ARMS)]
        it = [sample["items"][i] for i in ids]
        out[m] = {"ids": ids, "orig": np.array([orig[m][i]["answer"] for i in ids]),
                  **{arm: np.array([ans[m][arm][i]["answer"] for i in ids]) for arm in ARMS},
                  "w": np.ones(len(ids)), "wpop": np.array([v["n_pool"] / n_in[(v["group"], v["stratum"])] for v in it]), "group": np.array([v["group"] for v in it]),
                  "stratum": np.array([skey(v["group"], v["stratum"]) for v in it])}
    return out


def boot(d: dict, stat, n: int = N_BOOT, seed: int = SEED) -> tuple:
    """Stratified bootstrap of stat(index array) -> (point, 2.5 %, 97.5 %); the same resamples for every statistic of one call, so differences are paired."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(d["stratum"] == s) for s in sorted(set(d["stratum"]))]
    pts = np.array(stat(np.arange(len(d["orig"]))), float)
    draws = np.array([stat(np.concatenate([rng.choice(g, len(g)) for g in groups])) for _ in range(n)], float)
    return pts, np.nanpercentile(draws, 2.5, axis=0), np.nanpercentile(draws, 97.5, axis=0)


def arm_stats(d: dict, idx: np.ndarray) -> list:
    """[agreement, kappa] for each arm in ARMS order, then rho for the two blank arms, then retest - arm agreement gaps for them."""
    st = [wstats(d[arm][idx], d["orig"][idx], d["w"][idx]) for arm in ARMS]
    k = {arm: s[2] for arm, s in zip(ARMS, st)}
    return [s[0] for s in st] + [s[2] for s in st] + [rho(k["cam_blank"], k["retest"]), rho(k["both_blank"], k["retest"]),
                                                      st[2][0] - st[0][0], st[2][0] - st[1][0]]


def cross_model(arrs: dict, sample: dict) -> tuple:
    """Opus vs Fable originals on the items both have: the other 'two image-based answers' reference."""
    ids = sorted(set(arrs["opus"]["ids"]) & set(arrs["fable"]["ids"]))
    o = dict(zip(arrs["opus"]["ids"], arrs["opus"]["orig"]))
    f = dict(zip(arrs["fable"]["ids"], arrs["fable"]["orig"]))
    w = dict(zip(arrs["opus"]["ids"], arrs["opus"]["w"]))
    return wstats(np.array([o[i] for i in ids]), np.array([f[i] for i in ids]), np.array([w[i] for i in ids]))


def pct(x: float) -> str:
    return f"{100 * x:.0f} %"


def fmt(p: float, lo: float, hi: float, pc: bool = False) -> str:
    return f"{pct(p)} [{pct(lo)}, {pct(hi)}]" if pc else f"{p:.2f} [{lo:.2f}, {hi:.2f}]"


def cmd_report(a) -> None:
    sample = load_sample()
    ans = MP.load_json(OUT / "answers.json", {})
    orig = {m: MP.load_json(MP.mdir(m) / "claude.json", {}) for m in MP.MODELS}
    arrs = arrays(sample, ans, orig)
    md = ["# B15 blank-image control: results", "",
          f"{len(sample['items'])} sampled items, the sample as drawn (balanced over moving / stopped / unsure, VRU-heavy) is the primary measure; the population-weighted line (weights N/n per stratum; pool = "
          f"consensus moving / stopped / unsure items outside the audit, {sum(sample['pool'].values())} items) is secondary. Stratified bootstrap, {N_BOOT} resamples, seed {SEED}, 95 % intervals; "
          f"kappa and rho as defined in `blank_check_prereg.md`.", ""]
    verdicts = {}
    names = {"cam_blank": "camera crops grey, BEV kept", "both_blank": "camera and BEV grey (priors only)", "retest": "real images again (reference)"}
    for m, d in arrs.items():
        n = len(d["ids"])
        pts, lo, hi = boot(d, lambda idx: arm_stats(d, idx))
        nA = len(ARMS)
        md += [f"## {m} ({MP.MODELS[m]['id']}), {n} items with all answers", "", "| arm | agreement with the model's own original answer | kappa | share unsure | share unparsed |", "|---|---|---|---|---|"]
        for j, arm in enumerate(ARMS):
            md.append(f"| {arm}: {names[arm]} | {fmt(pts[j], lo[j], hi[j], True)} | {fmt(pts[nA + j], lo[nA + j], hi[nA + j])} | {pct(float((d['w'] * (d[arm] == 'unsure')).sum() / d['w'].sum()))} | "
                      f"{pct(float((d[arm] == '?').mean()))} |")
        md += ["", f"rho (kappa blank / kappa retest): camera grey {fmt(pts[2 * nA], lo[2 * nA], hi[2 * nA])}; both grey {fmt(pts[2 * nA + 1], lo[2 * nA + 1], hi[2 * nA + 1])}.",
               f"Agreement gap to the retest (points): camera grey {100 * pts[2 * nA + 2]:.0f} [{100 * lo[2 * nA + 2]:.0f}, {100 * hi[2 * nA + 2]:.0f}]; "
               f"both grey {100 * pts[2 * nA + 3]:.0f} [{100 * lo[2 * nA + 3]:.0f}, {100 * hi[2 * nA + 3]:.0f}].", ""]
        v = reading(pts[2 * nA + 1], pts[nA + 2], lo[2 * nA + 1], hi[2 * nA + 1])
        va = reading(pts[2 * nA], pts[nA + 2], lo[2 * nA], hi[2 * nA])
        verdicts[m] = v
        md += [f"**Reading ({m}), both-blank arm: {v}.** Camera-grey arm for the source of the signal: {va.split(' (')[0]}.", ""]
        md += ["Population-weighted (secondary): " + "; ".join(f"{arm} agreement {pct(wstats(d[arm], d['orig'], d['wpop'])[0])}, kappa {wstats(d[arm], d['orig'], d['wpop'])[2]:.2f}" for arm in ARMS)
               + f"; rho both grey {rho(wstats(d['both_blank'], d['orig'], d['wpop'])[2], wstats(d['retest'], d['orig'], d['wpop'])[2]):.2f}.", ""]
        for g in ("vru", "vehicle"):
            s = d["group"] == g
            if s.sum():
                md.append(f"- {g} ({int(s.sum())} items): " + "; ".join(f"{arm} agreement {pct(wstats(d[arm][s], d['orig'][s], d['w'][s])[0])}, kappa {wstats(d[arm][s], d['orig'][s], d['w'][s])[2]:.2f}" for arm in ARMS))
        md += ["", "Answers of the both-grey arm against the original (rows original, columns grey; counts, unweighted):", "", "| original \\ grey | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
        for c in LABELS:
            s = d["orig"] == c
            if s.sum():
                md.append(f"| {c} ({int(s.sum())}) | " + " | ".join(str(int(((d['both_blank'] == c2) & s).sum())) for c2 in LABELS) + " |")
        md.append("")
    if len(arrs) == 2 and all(len(d["ids"]) for d in arrs.values()):
        ca, ce, ck = cross_model(arrs, sample)
        md += [f"Reference, the two models' original answers on the same items: agreement {pct(ca)}, kappa {ck:.2f} (independence baseline {pct(ce)}).", ""]
        overall = next(iter(verdicts.values())).split(" (")[0] if len({v.split(" (")[0] for v in verdicts.values()}) == 1 else "SPLIT: " + ", ".join(f"{m} {v.split(' (')[0]}" for m, v in verdicts.items())
        md += [f"## Overall reading: {overall}", ""]
    md.append(f"Cost of this check: ${spent_here():.2f} of {CAP_USD:.0f} USD; motion budget in total ${MP.spent() + spent_here():.2f} of {MP.CAP_USD:.0f} USD.")
    (OUT / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["sample", "blanks", "submit", "collect", "cost", "report"])
    ap.add_argument("--arm", choices=list(ARMS), default="cam_blank")
    ap.add_argument("--models", default="opus,fable")
    ap.add_argument("--cap", type=float, default=CAP_USD)
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--retry", action="store_true", help="submit: only the items of this arm and model that have no answer yet")
    a = ap.parse_args()
    {"sample": cmd_sample, "blanks": cmd_blanks, "submit": cmd_submit, "collect": cmd_collect, "cost": cmd_cost, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
