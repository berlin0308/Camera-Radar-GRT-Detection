"""explore/motion-audit: score Yihao's motion audit against the registered v5 6.1 bar, count the usable motion labels, and (descriptive) re-stratify the
fifth walking / standing recall of explore/standing-vru with the Claude consensus labels. CPU only, dev folds only, reads small files (no images, no caches).

  IQ1M_DATA=<root>/data_s4 IQ1M_STRIDE=4 python explore/motion_audit.py --export <export.json> --out docs/explore/motion-audit-assets [--val-rows val_rows.json]

The registered bar (docs/designs/v5-detection-first.md 6.1): agreement of Yihao with Claude on items BOTH models call moving or stopped >= 0.85 and the
lower 95 % Wilson bound >= 0.75, per class. detect/motion_score.py's "all" line is agreement over every audited item (unsure and ignore included); it is
reported too, but it is not the bar.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis/standing_vru"))

import numpy as np  # noqa: E402

from detect.motion_score import BAR_LOWER, BAR_RATE, merge_exports, score, wilson  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

MV = Path(DATA) / "labels/motion_v5"
AUTO = Path(DATA) / "results/v4_amend/motion_labels"
FOLDS = ("fifth", "central", "ptbreeze")
ANS = ("moving", "stopped", "unsure", "ignore")
NEAR, FAR = 10.0, 22.37
GROUPS = ("vru", "vehicle")


def md(rows, header):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def wfmt(k, n):
    if n == 0:
        return "n = 0"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def adjudicated_bar(y: dict, items: dict, adj: dict, M: list, R: dict) -> None:
    """The bar re-read with Po-Lin's adjudication replacing Yihao's answer on the adjudicated items (a post-hoc reading; the raw bar above stays the registered one)."""
    ya = {**y, **adj["answers"]}
    rows, R["bar_adjudicated"] = [], {}
    for g in GROUPS:
        ids = [i for i, k in items.items() if k["group"] == g and k["consensus"] in ("moving", "stopped")]
        k_ = sum(ya[i] == items[i]["consensus"] for i in ids)
        lo, hi = wilson(k_, len(ids))
        ok = k_ / len(ids) >= BAR_RATE and lo >= BAR_LOWER
        changed = [i for i in ids if i in adj["answers"]]
        R["bar_adjudicated"][g] = {"agree": k_, "n": len(ids), "wilson": [lo, hi], "pass": ok,
                                   "adjudicated": {i: [y[i], adj["answers"][i], items[i]["consensus"]] for i in changed}}
        rows.append([g, wfmt(k_, len(ids)), "**PASS**" if ok else "**FAIL**", len(changed), sum(adj["answers"][i] == items[i]["consensus"] for i in changed)])
    M += [f"### A2. POST-HOC: the bar after adjudication by {adj['adjudicator']} ({adj['date']}) of the misses above", "",
          adj["procedure"], "", *md(rows, ["class", "agreement [Wilson 95 %]", "bar", "items adjudicated", "adjudicator = consensus"]), ""]


def audit_tables(exp: dict, akey: dict, key: dict, M: list, R: dict, adj: dict | None = None) -> None:
    items, strata = akey["items"], akey["strata"]
    y = {i: v["answer"] for i, v in exp["audit"].items()}
    assert set(y) == set(items), "audit ids differ from the key"
    # ---- 1. the registered bar: consensus moving / stopped only, per class
    rows, R["bar"] = [], {}
    for g in GROUPS:
        ids = [i for i, k in items.items() if k["group"] == g and k["consensus"] in ("moving", "stopped")]
        k_ = sum(y[i] == items[i]["consensus"] for i in ids)
        lo, hi = wilson(k_, len(ids))
        ok = k_ / len(ids) >= BAR_RATE and lo >= BAR_LOWER
        # weighted to the pass: agree/moving and agree/stopped strata at their pass size
        num = den = 0.0
        for c in ("moving", "stopped"):
            st = f"{g}/agree/{c}"
            ii = [i for i in ids if items[i]["stratum"] == st]
            num += strata[st]["pop"] * sum(y[i] == c for i in ii) / len(ii)
            den += strata[st]["pop"]
        # definite against definite (Yihao's unsure / ignore left out of the denominator): a sensitivity, not the bar
        dd = [i for i in ids if y[i] in ("moving", "stopped")]
        kd = sum(y[i] == items[i]["consensus"] for i in dd)
        per = {c: (sum(y[i] == c for i in ids if items[i]["consensus"] == c), sum(items[i]["consensus"] == c for i in ids)) for c in ("moving", "stopped")}
        R["bar"][g] = {"agree": k_, "n": len(ids), "rate": k_ / len(ids), "wilson": [lo, hi], "pass": ok, "weighted": num / den,
                       "definite_only": [kd, len(dd)], "per_label": per}
        rows.append([g, wfmt(k_, len(ids)), "**PASS**" if ok else "**FAIL**", f"{num / den:.3f}", wfmt(*per["moving"]), wfmt(*per["stopped"]), wfmt(kd, len(dd))])
    M += ["### A. Registered v5 6.1 bar: Yihao vs consensus on items both models call moving or stopped", "",
          f"Bar: agreement >= {BAR_RATE} and Wilson 95 % lower bound >= {BAR_LOWER}, per class. Raw = over the audited items; weighted = the agree/moving and agree/stopped strata re-weighted to their size in the pass (point estimate).", "",
          *md(rows, ["class", "agreement [Wilson 95 %]", "bar", "weighted", "consensus moving: Yihao moving", "consensus stopped: Yihao stopped",
                     "sensitivity: Yihao's unsure / ignore dropped"]), ""]
    # the misses on definite consensus labels, with the automatic track facts (for Po-Lin's adjudication)
    miss = []
    for i, k in items.items():
        if k["consensus"] in ("moving", "stopped") and y[i] != k["consensus"]:
            r = key[i]
            miss.append([i, k["group"], k["consensus"], y[i], r["fold"], f"{r['range']:.1f}", r["n"], k["opus_d"], k["fable_d"]])
    R["definite_misses"] = miss
    M += ["Misses on definite consensus labels (to adjudicate; d = the models' displacement estimate in m over 2 s, n = automatic track samples):", "",
          *md(miss, ["id", "class", "consensus", "Yihao", "fold", "range m", "n", "Opus d", "Fable d"]), ""]
    if adj:
        adjudicated_bar(y, items, adj, M, R)
    # ---- 2. what Yihao answered, per stratum (where the 27 ignore and 7 unsure fall)
    rows = []
    by = defaultdict(Counter)
    for i, k in items.items():
        by[k["stratum"]][y[i]] += 1
    for st in sorted(by):
        c = by[st]
        rows.append([st, strata[st]["pop"], sum(c.values())] + [c[a] for a in ANS])
    tot = Counter(y.values())
    rows.append(["**all**", sum(s["pop"] for s in strata.values()), len(y)] + [tot[a] for a in ANS])
    M += ["### B. Yihao's answers per stratum (stratum = class / agree or disagree / Opus-Fable answer pair; pop = items in the pass)", "", *md(rows, ["stratum", "pop", "audited"] + list(ANS)), ""]
    R["yihao_by_stratum"] = {st: dict(c) for st, c in by.items()}
    # ---- 3. confusion per class, consensus x Yihao, and each model x Yihao
    for who in ("consensus", "opus", "fable"):
        for g in GROUPS:
            cm = {c: Counter(y[i] for i, k in items.items() if k["group"] == g and k[who] == c) for c in ANS}
            R.setdefault("confusion", {}).setdefault(who, {})[g] = {c: dict(v) for c, v in cm.items()}
    rows = []
    for g in GROUPS:
        cm = R["confusion"]["consensus"][g]
        rows += [[g, c] + [cm[c].get(a, 0) for a in ANS] for c in ANS]
    M += ["### C. Confusion, consensus (rows) x Yihao (columns), per class (sample counts, not re-weighted)", "", *md(rows, ["class", "consensus \\ Yihao"] + list(ANS)), ""]
    # ---- 4. disagreements: who is closer to Yihao, per class and per answer pair
    rows = []
    for g in GROUPS:
        dis = [i for i, k in items.items() if k["group"] == g and k["disagree"]]
        o = sum(y[i] == items[i]["opus"] != items[i]["fable"] for i in dis)
        f = sum(y[i] == items[i]["fable"] != items[i]["opus"] for i in dis)
        ne = sum(y[i] not in (items[i]["opus"], items[i]["fable"]) for i in dis)
        # weighted to the pass
        wo = wf = wn = wt = 0.0
        for st in {items[i]["stratum"] for i in dis}:
            ii = [i for i in dis if items[i]["stratum"] == st]
            p = strata[st]["pop"] / len(ii)
            wo += p * sum(y[i] == items[i]["opus"] for i in ii)
            wf += p * sum(y[i] == items[i]["fable"] for i in ii)
            wn += p * sum(y[i] not in (items[i]["opus"], items[i]["fable"]) for i in ii)
            wt += p * len(ii)
        rows.append([g, len(dis), o, f, ne, f"{wo / wt:.2f}", f"{wf / wt:.2f}", f"{wn / wt:.2f}"])
        R.setdefault("disagreements", {})[g] = {"n": len(dis), "opus_only": o, "fable_only": f, "neither": ne, "weighted": [wo / wt, wf / wt, wn / wt]}
    M += ["### D. Where Opus and Fable disagree: which model Yihao sides with", "",
          *md(rows, ["class", "audited", "Opus only", "Fable only", "neither", "Opus, weighted", "Fable, weighted", "neither, weighted"]), ""]
    # unsure-vs-definite pairs: does Yihao pick the definite answer?
    rows = []
    for g in GROUPS:
        ii = [i for i, k in items.items() if k["group"] == g and k["disagree"] and "unsure" in (k["opus"], k["fable"]) and {k["opus"], k["fable"]} != {"unsure", "ignore"}]
        defin = {i: (items[i]["opus"] if items[i]["fable"] == "unsure" else items[i]["fable"]) for i in ii}
        k_ = sum(y[i] == defin[i] for i in ii)
        opus_u = [i for i in ii if items[i]["opus"] == "unsure"]
        rows.append([g, len(ii), wfmt(k_, len(ii)), sum(y[i] == "unsure" for i in ii), len(opus_u), sum(y[i] == defin[i] for i in opus_u)])
    M += ["Unsure against a definite answer (moving or stopped): Yihao takes the definite one", "",
          *md(rows, ["class", "items", "Yihao = the definite answer", "Yihao unsure", "of which Opus said unsure", "and Yihao took Fable's answer"]), ""]
    # ---- 5. what a human says about the consensus-unsure population (weighted to the pass)
    rows = []
    for g in GROUPS:
        acc, tot_w = Counter(), 0.0
        for st, s in strata.items():
            if not st.startswith(g + "/"):
                continue
            ii = [i for i, k in items.items() if k["stratum"] == st and k["consensus"] == "unsure"]
            if not ii:
                continue
            p = s["pop"] / len(ii)
            for i in ii:
                acc[y[i]] += p
            tot_w += p * len(ii)
        rows.append([g, f"{tot_w:.0f}"] + [f"{acc[a] / tot_w:.2f}" for a in ANS])
        R.setdefault("unsure_population_yihao", {})[g] = {a: acc[a] / tot_w for a in ANS} | {"pop": tot_w}
    M += ["### E. Consensus-unsure items (both unsure, or the models disagree): what Yihao says, weighted to the pass", "",
          *md(rows, ["class", "items in pass"] + list(ANS)), ""]


_TRUTH = None


def truth_group(r: dict) -> str | None:
    """The group of the det-v1-dev S0 *counted* truth this candidate box became (None: removed, ignore region, unresolved, or a class change to nothing)."""
    global _TRUTH
    if _TRUTH is None:
        from detect.gt_build import ROOT, state
        recs = json.load(open(ROOT / "det-gt-v1-dev/boxes.json"))
        _TRUTH = {(b["trace"], b["row"], b["source"], b["src_idx"]): next((t.group for t in state(b, b["final"], "S0") if t.kind == "counted"), None) for b in recs}
    return _TRUTH.get((r["trace"], r["row"], r["source"], r["src_idx"]))


def counted_labels(fold: str, truths_only: bool = False) -> list:
    out = [r for r in json.load(open(AUTO / f"{fold}.json"))["labels"] if r["counted"] and r["range"] < FAR]
    return [r for r in out if truth_group(r) == r["group"]] if truths_only else out


def usable_counts(key: dict, con: dict, val_rows: dict | None, M: list, R: dict) -> dict:
    """motion-v5 per counted box: automatic label, else consensus (by scenario). Scenario 'reg' = the registered reading (vehicle passes, VRU fails),
    'both' = if the VRU consensus is upheld (e.g. after Po-Lin adjudicates the misses)."""
    ix = {(r["trace"], r["row"], r["source"], r["src_idx"]): i for i, r in key.items()}
    for base in ("candidates", "truths"):
        _usable_table(key, con, ix, base, M, R)
    _fifth_rows(con, ix, val_rows, M, R)


def _usable_table(key, con, ix, base, M, R):
    out = {}
    for sc, groups in (("auto", ()), ("reg", ("vehicle",)), ("both", ("vru", "vehicle"))):
        cnt = Counter()
        for f in FOLDS:
            for r in counted_labels(f, base == "truths"):
                m = r["motion"]
                if m == "unknown":
                    i = ix.get((r["trace"], r["row"], r["source"], r["src_idx"]))
                    if i is not None and r["group"] in groups and con[i]["label"] in ("moving", "stopped"):
                        m = con[i]["label"]
                    elif i is not None and con[i]["label"] == "ignore" and r["group"] in groups:
                        m = "ignore"
                b = "near" if r["range"] < NEAR else "far"
                cnt[(f, r["group"], b, m)] += 1
        out[sc] = cnt
    R.setdefault("usable_counts", {})[base] = {sc: {"|".join(k): v for k, v in c.items()} for sc, c in out.items()}
    rows = []
    for f in FOLDS:
        for g in GROUPS:
            for b in ("near", "far"):
                a, r_, bo = out["auto"], out["reg"], out["both"]
                row = [f, g, b]
                for sc in (a, r_, bo):
                    row.append(f"{sc[(f, g, b, 'moving')]} / {sc[(f, g, b, 'stopped')]} / {sc[(f, g, b, 'unknown')] + sc[(f, g, b, 'ignore')]}")
                rows.append(row)
    title = {"candidates": "F1. det-v1 candidate boxes with a motion label (Amendment A 'counted': not in a vehicle, not occluded; the basis of the plan's Table v5-5 counts)",
             "truths": "F2. Only candidates that are det-v1-dev S0 counted truths of the same class (what an AP stratum scores)"}[base]
    M += [f"### {title}: moving / stopped / unknown, final folds excluded, near [0, 10) m, far [10, 22.37) m", "",
          "Automatic = Amendment A only. Registered 6.1 (raw) = automatic + consensus moving / stopped for the class that passes raw (vehicle). After adjudication = both classes (A2). "
          "Unknown includes consensus unsure and ignore. The Claude pass covered near boxes only, so far cells never change. No evaluation-region (FOV) filter.", "",
          *md(rows, ["fold", "class", "range", "automatic", "6.1 raw (vehicle only)", "6.1 after adjudication (VRU + vehicle)"]), ""]


def _fifth_rows(con, ix, val_rows, M, R):
    # fifth test rows (all of outdoor/fifth's labelled rows = Fold.frames) and fifth validation rows (on central / ptbreeze.back)
    if val_rows:
        vr = {(t, r) for t, rr in val_rows["fifth"]["val"].items() for r in rr}
        cnt = Counter()
        for f in FOLDS:
            for r in counted_labels(f, True):
                if r["range"] >= NEAR:
                    continue
                where = "fifth test" if r["trace"] == "outdoor/fifth" else ("fifth val" if (r["trace"], r["row"]) in vr else None)
                if where is None:
                    continue
                i = ix.get((r["trace"], r["row"], r["source"], r["src_idx"]))
                c = con[i]["label"] if (i is not None and r["motion"] == "unknown") else None
                cnt[(where, r["group"], r["motion"] if r["motion"] != "unknown" else f"unknown->{c}")] += 1
        R["fifth_rows"] = {"|".join(k): v for k, v in cnt.items()}
        R["fifth_val_rows_with_motion_labels"] = sum(1 for k in cnt if k[0] == "fifth val")
        rows = []
        for where in ("fifth test", "fifth val"):
            for g in GROUPS:
                rows.append([where, g, cnt[(where, g, "moving")], cnt[(where, g, "stopped")]] + [cnt[(where, g, f"unknown->{c}")] for c in ANS] + [cnt[(where, g, "unknown->None")]])
        M += ["### G. Near det-v1 S0 truths on fold fifth's rows with v5 detector outputs (test = outdoor/fifth's 2,725 labelled rows; val = fold fifth's validation rows on central and ptbreeze.back)", "",
              *md(rows, ["rows", "class", "auto moving", "auto stopped", "unknown -> consensus moving", "-> stopped", "-> unsure", "-> ignore", "unknown, not an item"]), ""]
    return None


def fifth_recall(key: dict, con: dict, M: list, R: dict) -> None:
    """Descriptive: standing-vru's fifth clean recall table (985 model-next test rows, same thresholds and bootstrap) with the motion strata re-drawn."""
    import svru_lib as L
    T = L.truths("fifth")
    L.rtok_tag(T)
    cols = ["c", "cr_grt", "cr_grt_5", "cr_cfar_1", "r_grt", "r_cfar_5"]
    for c in cols:
        L.attach(T, "fifth", c, "clean")
    idx = defaultdict(list)
    for i, r in key.items():
        if r["fold"] == "fifth":
            idx[(r["trace"], r["row"], r["source"])].append((i, r["box"]["x"], r["box"]["y"]))
    cl = []
    for tr, row, src, x, y, mo in zip(T.trace, T.row, T.source, T.x, T.y, T.motion):
        lab = None
        if mo == "unknown" and idx.get((tr, row, src)):
            i, bx, by = min(idx[(tr, row, src)], key=lambda z: (z[1] - x) ** 2 + (z[2] - y) ** 2)
            if np.hypot(bx - x, by - y) < 0.05:
                lab = con[i]["label"]
        cl.append(lab)
    T["consensus"] = cl
    near = T.near_vru.to_numpy()
    mo, cs = T.motion.to_numpy(), T.consensus.to_numpy()
    strata = {"walking, auto": near & (mo == "moving"), "standing, auto": near & (mo == "stopped"),
              "walking, auto + consensus": near & ((mo == "moving") | (cs == "moving")), "standing, auto + consensus": near & ((mo == "stopped") | (cs == "stopped")),
              "added: consensus moving": near & (cs == "moving"), "added: consensus stopped": near & (cs == "stopped"),
              "still unknown": near & (mo == "unknown") & ~np.isin(cs, ["moving", "stopped"])}
    nfr = int(T.groupby(["trace", "row"]).ngroups)
    B = L.Boot(T)

    def episodes(mask):
        n = 0
        for tr in set(T.trace[mask]):
            r = np.sort(T.row[mask & (T.trace == tr).to_numpy()].unique())
            n += 1 + int((np.diff(r) > 12).sum()) if len(r) else 0
        return n
    ep = {k: episodes(m) for k, m in strata.items()}
    R["fifth_recall_counts"] = {k: [int(m.sum()), ep[k]] for k, m in strata.items()}
    rows, rec = [], {}
    names = {"c": "C", "cr_grt": "C+R-GRT", "cr_grt_5": "C+R-GRT-5", "cr_cfar_1": "C+R-CFAR-1", "r_grt": "R-GRT head", "r_cfar_5": "R-CFAR-5 head", "rtok": "R-tok"}
    thr = {}
    for c in cols + ["rtok"]:
        thr[c] = L.op_threshold(L.det_table("fifth", c, "clean"), nfr)
        tag = f"{c}|clean"
        h = (T[f"{tag}_hit"] & (T[f"{tag}_score"] >= thr[c])).to_numpy()
        cells = {k: B.rate(h, m) for k, m in strata.items()}
        rec[c] = {k: list(v) for k, v in cells.items()}
        rows.append([names[c], f"{thr[c]:.3f}"] + [L.fmt(cells[k]) for k in strata])
    R["fifth_recall"] = rec
    R["fifth_thresholds"] = thr
    # paired differences on the re-drawn strata
    drows = []
    for a_, b_ in (("cr_grt", "c"), ("cr_cfar_1", "c"), ("cr_grt", "cr_cfar_1"), ("r_grt", "r_cfar_5")):
        ha = (T[f"{a_}|clean_hit"] & (T[f"{a_}|clean_score"] >= thr[a_])).to_numpy()
        hb = (T[f"{b_}|clean_hit"] & (T[f"{b_}|clean_score"] >= thr[b_])).to_numpy()
        d = {k: B.diff(ha, hb, strata[k]) for k in ("walking, auto", "standing, auto", "walking, auto + consensus", "standing, auto + consensus")}
        R.setdefault("fifth_diffs", {})[f"{a_}-{b_}"] = {k: list(v) for k, v in d.items()}
        drows.append([f"{names[a_]} - {names[b_]}"] + [L.fmtd(d[k]) for k in d])
    hdr = [f"{k} (n={int(m.sum())}, {ep[k]} ep.)" for k, m in strata.items()]
    M += ["### H. DESCRIPTIVE: fifth clean near-VRU recall at 0.1 FP/frame, motion strata re-drawn with the VRU consensus (FAILED the 6.1 bar raw, PASSES after Po-Lin's adjudication, A2)", "",
          "Same 985 rows, thresholds, matching and 10 s block bootstrap (2,000 draws) as explore/standing-vru section 2.1; ep. = episodes (rows <= 12 apart).", "",
          *md(rows, ["column", "threshold"] + hdr), "",
          "Paired recall differences:", "", *md(drows, ["difference", "walking, auto", "standing, auto", "walking, auto + consensus", "standing, auto + consensus"]), ""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-rows", default=None, help="json {fold: {'val': {trace: rows}}} from sbev.gate_v5.val_rows_v5 (needs the nrdk submodule; written once)")
    ap.add_argument("--adjudication", default=None, help="json {adjudicator, date, procedure, answers: {id: answer}}: adds the post-hoc bar A2")
    ap.add_argument("--no-recall", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exp = merge_exports([json.load(open(a.export))])
    akey = json.load(open(MV / "sheet/audit_key.json"))
    key = json.load(open(MV / "key.json"))["items"]
    con = json.load(open(MV / "consensus.json"))
    R, M = {"scorer": score(exp, akey)}, ["# Motion audit tables (generated by explore/motion_audit.py)", ""]
    audit_tables(exp, akey, key, M, R, json.load(open(a.adjudication)) if a.adjudication else None)
    usable_counts(key, con, json.load(open(a.val_rows)) if a.val_rows else None, M, R)
    if not a.no_recall:
        fifth_recall(key, con, M, R)
    (out / "tables.md").write_text("\n".join(M) + "\n")
    (out / "results.json").write_text(json.dumps(R, indent=1, default=str))
    print("\n".join(M))


if __name__ == "__main__":
    main()
