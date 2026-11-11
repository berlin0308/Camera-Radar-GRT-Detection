"""Build the Protocol v4 catch-up deck (Claude Slides files: project/deck.json + project/slides/<id>.html).

  envs/grt/bin/python presentation/v4-catchup/build_deck.py --root <folder>
Every table number comes from docparse.py (merged docs); prose numbers are copied from the cited doc or Notion page and cited on the slide.
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import docparse as D  # noqa: E402
from slidekit import *  # noqa: E402,F401,F403
from slidekit import BLOBS  # noqa: E402

NUMJ = json.loads((HERE / "figs/numbers.json").read_text())
SL = []  # (id, section, fn)


def mn(t):
    return re.sub(r"(?<![\w.])-(?=\d)", "−", t)


def no(*ids):
    pos = {x[0]: i for i, x in enumerate(SL, 1)}
    return ", ".join(str(pos[i]) for i in ids)


def reg(sid, sec):
    def deco(fn):
        SL.append((sid, sec, fn))
        return fn
    return deco


TA_SRC = "docs/v4-trackA-results.md"
SECTIONS = {
    "s0": ("Orientation: timeline, index, how to read the deck", "cover"),
    "s1": ("Tests 1 to 5: Track A verdicts, per-condition table, paired CIs, MetaBEV, seed check", "t1a"),
    "s2": ("Tests 6 and 7: the Explore lane (rain normaliser, sensor selection, radar representation)", "t6a"),
    "s3": ("Test 8: Amendment A (strata, controls), status and pre-score checks", "t8a"),
    "s4": ("Tests 9 to 11: real-world captures, metric agreement, det-v1 labels", "t9a"),
    "s5": ("Latest metric tables", "tab1"),
    "s6": ("Patterns to insights, and how to dig deeper", "pat1"),
}


# ===================================================================== 0. orientation
@reg("cover", "s0")
def _(n, N):
    body = (f'<div style="display:flex;flex-direction:column;gap:26px;justify-content:center;flex:1">'
            f'<h1 style="font-size:78px;font-weight:500;line-height:1.1;color:{INK}">Protocol v4 since the freeze: every test, what it showed, what to dig into</h1>'
            + p("A catch-up deck for Po-Lin: one section per test, the latest metric tables, the patterns and the insights they support", 36, weight=300)
            + f'<hr style="border-top:3px solid {INK};width:1696px">'
            + p("Master 4e8f93b · results through 2026-11-11 · development folds only (fifth, central, ptbreeze) · weather is simulated unless a slide says REAL", 28, MUT)
            + p("Not the oral deck: the 11/16 teaching deck for Matt is separate and unchanged. Pending items show no numbers.", 28, MUT)
            + "</div>")
    return (f'<section id="cover" data-transition="fade" style="background:#FFFFFF;color:{INK};font-family:{FONT};padding:130px 112px 120px;display:flex;flex-direction:column;gap:20px">\n'
            + body + "\n<aside>Catch-up for Po-Lin after Protocol v4 was frozen. Each test gets the same four parts: what was asked and when, what ran and what it cost, the result with confidence intervals, and a likely cause labelled hypothesis or measured with what to analyse next. Then the latest metric tables, the patterns and insights with their strength, and how to dig deeper ranked by cost.</aside>\n</section>\n")


@reg("timeline", "s0")
def _(n, N):
    days = [
        ("11/07", "Protocol v4 adopted", ["Revision 3 plus the 5-sweep CFAR change", "Track A budget 157 GPU-h approved"], INK),
        ("11/08 to 11/09", "Track A readout, Explore lane", ["Interim: fifth and central fail C1 and C2", "PR #16 merged 11/9: 3 dev folds, all KILL", "Explore: sensor selection, radar representation, multi-frame GRT, real-rain literature"], ORANGE),
        ("11/10", "Reframe", ["Po-Lin “Approve amend”: Amendment A (PR #17)", "Amendment infrastructure (PR #18)", "Rain normaliser run on central and ptbreeze"], PURPLE),
        ("11/11 morning", "Controls and cost", ["Strata scorer (PR #21), latency (PR #22)", "MetaBEV 3 folds and seed 1 (PR #19)", "RA frozen; RA and CFAR-1 training"], BLUE),
        ("11/11 later", "Real world, CIs", ["Real captures scored: night reproduces (PR #20, #23)", "REAL figure (PR #24, #26)", "Paired CIs (#25), F@0.5 CIs (#27), detection sheets (#28)"], TEAL),
    ]
    cols = []
    for d, t, items, c in days:
        lis = "".join(f"<li>{i}</li>" for i in items)
        cols.append(f'<div style="flex:1;background:{CARD};border-top:8px solid {c};padding:18px 20px;display:flex;flex-direction:column;gap:10px">'
                    f'<p style="font-size:26px;font-weight:600;color:{c}">{d}</p><p style="font-size:28px;font-weight:600;line-height:1.2">{t}</p>'
                    f'<ul style="font-size:24px;line-height:1.3;color:{INK}">{lis}</ul></div>')
    body = (row(*cols, gap=16, align="stretch")
            + p("Counts: 11 tests since the freeze (index next). Every PR above is merged to master; Explore branches were archived to git bundles. Budget lines: Track A 176.1 GPU-h booked (157 approved, raised by Po-Lin to about 171, stop 178); Amendment A about 50, raised to a line of 65 by Po-Lin (“All 3 folds, ~65”); real world 0.57 of 2.", 27))
    return slide("timeline", "What happened since Protocol v4 was adopted (11/07 to 11/11)", body, n, N,
                 "main-handoff.md (read-only); docs/experiments.md Protocol v4; ledger lines in docs/v4-trackA-results.md and docs/v4-realworld-results.md.",
                 "Five days, eleven tests. Dates and PR numbers come from main-handoff.md and the merged docs. Track A ledger 176.1 GPU-h. Amendment A budget line stop 65 after Po-Lin said All 3 folds, about 65.")


@reg("index", "s0")
def _(n, N):
    rows = [
        ("1", "Track A: C1, C1 degraded, C2 on 3 dev folds", "KILL on all three", "pre-registered", no("t1a", "t1b")),
        ("2", "Per-condition table", "GRT fusion flat in night, snow, smoke; behind in rain, mud", "dev-fold descriptive", no("t2a", "t2b")),
        ("3", "Paired GRT − CFAR with CIs (PR #25)", "62 of 69 fold cells exclude 0", "dev-fold descriptive", no("t3a", "t3b")),
        ("4", "MetaBEV switched-modality training; what counts as degraded", "best on a missing sensor, worse on clean; degraded = our simulator", "pre-registered secondary", no("t4a", "t4c")),
        ("5", "Seed 1 on fifth", "C1 gap not larger than seed spread; no more seeds (Po-Lin 11/11)", "pre-registered", no("t5")),
        ("6", "Rain noise-floor normaliser", "fixes rain S3 on all 3 folds, not S4; sample frame", "exploratory", no("t6a", "t6b")),
        ("7", "Sensor selection (reference only); radar representation", "token probe beats occupancy; R-tok has no result yet", "exploratory", no("t7a", "t7d")),
        ("8", "Amendment A: strata, controls, latency", "some pre-score checks done; RA, CFAR-1, AP pending", "pre-registered, running", no("t8a", "t8d")),
        ("9", "Real-world captures (REAL)", "night reproduces; day radar weak", "pre-registered, REAL", no("t9a", "t9c")),
        ("10", "F@0.5 CIs and metric agreement (PR #27)", "54 agree, 0 disagree of 69", "added after readout", no("t10a", "t10b")),
        ("11", "det-v1 labels; real-world detection", "labels pending; heads find 5 of 59 VRUs; at 2 to 10 m the map is not the cause", "pending; qualitative", no("t11", "t11d")),
    ]
    body = table(["#", "Test", "Where it stands", "Strength", "Slides"], [list(r) for r in rows], [5, 31, 36, 18, 10], size=24)
    return slide("index", "Eleven tests, one line each", body, n, N,
                 "Sources per slide in its footer. Strength labels are explained on the next slide.",
                 "Index of the deck. Each test section has the same four parts. Strength tells how far to trust a result: pre-registered, development-fold descriptive, exploratory, real, or pending.")


@reg("guide", "s0")
def _(n, N):
    left = col(
        card("Columns (all Simple-BEV, camera encoder from nuScenes; not for Oshkosh)", "<b>C</b> camera only · <b>R-GRT</b> GRT map thresholded, radar alone · <b>C+R-CFAR</b> camera + CFAR points (5 sweeps) · <b>C+R-GRT</b> camera + GRT map (1 frame) · <b>MetaBEV</b> GRT input trained with switched modalities · <b>RA</b> range-azimuth map, no learning (pending)", PURPLE, 25),
        card("Metrics", "<b>Chamfer</b> in metres, lower is better (primary). <b>F@0.5</b> at 0.5 m, higher is better (secondary). <b>mCE</b> = Chamfer relative to C+R-CFAR over 5 conditions, below 1 is better. <b>CI</b> = paired 10 s block bootstrap, 95 %.", BLUE, 25),
        card("Rows", "clean; night, rain, snow, smoke, mud at S1 to S4 (21 rows); camera absent, radar absent. Weather is <b>simulated</b> (radar protocol v3.2); night radar = clean by construction.", TEAL, 25),
        width=830, gap=12)
    chips = [("PRE-REGISTERED", "bar set before any score", TEAL), ("DEV-FOLD DESCRIPTIVE", "three development folds, one seed; a finding, not a claim", INK),
             ("EXPLORATORY", "Explore lane, post hoc, no pre-registered bar", ORANGE), ("REAL", "our own red-rover captures, not simulated", GREEN),
             ("ADDED AFTER READOUT", "requested after seeing results; no verdict changes", MUT), ("DERIVED HERE", "computed for this deck from merged tables", PURPLE),
             ("PENDING", "running or waiting; no numbers shown", BAR)]
    rights = "".join(f'<div style="display:flex;flex-direction:row;gap:16px;align-items:center"><p style="width:330px;font-size:23px;font-weight:600;color:#FAFAFA;background:{c};padding:6px 10px;text-align:center">{t}</p><p style="font-size:24px;line-height:1.25;width:480px">{d}</p></div>' for t, d, c in chips)
    body = row(left, col(p("Evidence labels (top right of each slide)", 28, weight=600), rights, gap=12, width=840), gap=26)
    return slide("guide", "How to read the deck: columns, metrics, evidence labels", body, n, N,
                 "docs/experiments.md Protocol v4; docs/designs/v4-amendment-strata.md; docs/design-system.md.",
                 "A reading guide. The key conventions: final folds are never touched; an insight here is a development-fold finding unless it was pre-registered and confirmed; a confidence interval that includes zero is never read as equality.")


# ===================================================================== Test 1
@reg("t1a", "s1")
def _(n, N):
    v = D.verdicts()
    rows = [[k.replace(", ", " ") if False else k] + [mn(c.replace("CI ", "CI ")) for c in vals[1:5]] for k, vals in v.items()]
    ask = card("TEST 1 · ASKED (11/07)", "Protocol v4, adopted by Po-Lin 11/07: replacing CFAR by GRT as the radar input of Simple-BEV should help clean and degraded rows (C1), and camera + radar should be no worse than its best single sensor in at least 19 of 21 rows (C2). Bars were fixed before any score.", TEAL, 25)
    ran = card("RAN · COST", "5 Simple-BEV columns on 3 development folds, seed 0, 21 rows zero-shot, clean-only training. 176.1 GPU-h booked (157 approved, extended). Merged 11/9 (PR #16) and 11/11 (PR #19).", BLUE, 25)
    tbl = table(["Claim", "fifth", "central", "ptbreeze", "Verdict"], rows, [11, 25, 25, 25, 14], size=23)
    body = row(col(ask, ran, width=560), col(p("RESULT: every pre-registered bar fails, so every claim is killed", 28, weight=600), tbl, p("A kill on any fold kills the claim. Final folds were not touched.", 24, MUT), width=1100), gap=36)
    return slide("t1a", "Test 1 · Track A: all three pre-registered claims are killed", body, n, N,
                 f"{TA_SRC}, “Verdicts, as pre-registered” (PR #16, #19).",
                 "Verdict table from the doc. C1 clean: GRT is below CFAR with a CI excluding 0 on ptbreeze only. C1 degraded: mCE below 1 on fifth and ptbreeze but the worst row is higher on every fold. C2: 12, 13 and 9 of 21 rows against a bar of 19. The bar is ours, after Yu et al. CVPRW 2023.", tag="pre")


@reg("t1b", "s1")
def _(n, N):
    im, h = img("c2grid", 1500, "Grid of 21 rows by 3 folds: which rows C+R-GRT is no worse than the best single sensor")
    cause = row(
        card("MEASURED", "三個 fold 掛掉的 row 幾乎一樣：<b>night S3 到 S4</b> 和 <b>smoke S2 到 S4</b>（R-GRT 單獨就贏 fusion），<b>mud S3 到 S4</b>（C 單獨贏）。ptbreeze 另外多 rain S2 到 S4 和 smoke S1。", TEAL, 25, grow=True),
        card("HYPOTHESIS · 我的猜測", "訓練只看 clean frame，網路沒學過「這個 sensor 已經壞了，別信它」，所以 fusion 被壞掉的那個 sensor 拖下去。還沒測；test 4 的 MetaBEV 也沒救回來（5、3、6 of 21 rows）。", ORANGE, 25, grow=True),
        card("NEXT (CPU)", "用存好的 logits 看 night S3：fusion 比 R-GRT 差的部分，是不是集中在遠處（camera depth 糊掉）？", INK, 25, grow=True), gap=16, align="stretch")
    body = col(f'<div style="align-self:center">{im}</div>', p("Each cell is one row of one fold. 12 / 13 / 9 of 21 rows pass; 14 / 14 / 10 if a CI that includes 0 counts as a pass.", 24, MUT), cause, gap=12)
    return slide("t1b", "Test 1 · Where C2 fails, and a likely reason", body, n, N,
                 f"{TA_SRC}, “C2 rows” of each fold (grid parsed from the doc). Reasons are hypotheses.",
                 "Grid parsed from the C2 tables. Two readings: rows where the sensor-limited single model beats the fusion are the rows where one sensor has been degraded to uselessness by construction (night camera, smoke camera, mud radar). Hypothesis only.", tag="pre", gap=10, pad_top=162)


# ===================================================================== Test 2
@reg("t2a", "s1")
def _(n, N):
    mt = D.mean_table()
    rows = []
    for c in D.CONDS:
        cells = []
        for s in D.SEV:
            g, cf = mt[f"{c}_{s}"]["C+R-GRT"][0], mt[f"{c}_{s}"]["C+R-CFAR"][0]
            win = "<b>" if g < cf else ""
            wend = "</b>" if g < cf else ""
            cells.append(f"{win}{g:.2f}{wend} / {cf:.2f}")
        rows.append([c.capitalize()] + cells)
    cl = mt["clean"]
    rows.insert(0, ["Clean", f"{cl['C+R-GRT'][0]:.2f} / {cl['C+R-CFAR'][0]:.2f}", "", "", ""])
    for k, lab in (("camera_absent", "Camera absent"), ("radar_absent", "Radar absent")):
        g, cf = mt[k]["C+R-GRT"][0], mt[k]["C+R-CFAR"][0]
        rows.append([lab, f"{g:.2f} / {cf:.2f}", "", "", ""])
    tbl = table(["Condition", "S1", "S2", "S3", "S4"], rows, [22, 19.5, 19.5, 19.5, 19.5], size=25)
    ask = card("TEST 2 · ASKED (11/10)", "Per-condition results for the 11/30 sync (night, rain, snow, smoke, mud, S1 to S4). Po-Lin: “Start both” (11/10); Eng built the table.", TEAL, 25)
    ran = card("RAN · COST", "CPU only, 0 GPU-h, from the stored Track A records; mean over fifth, central, ptbreeze.", BLUE, 25)
    body = row(col(ask, ran, p("Each cell: <b>C+R-GRT</b> / C+R-CFAR, Chamfer in metres. Bold = GRT input lower. Seed 0.", 25, MUT), width=470),
               col(p("RESULT: GRT input is lower in night, snow, smoke, mud S1 to S2, camera absent; CFAR input in rain and mud S3 to S4", 27, weight=600), tbl, width=1190), gap=36)
    return slide("t2a", "Test 2 · Per-condition table (mean of 3 folds, GRT / CFAR)", body, n, N,
                 f"{TA_SRC}, “By condition, mean over the folds” (CIs there; the paired differences are test 3).",
                 "Table from the By condition section. The five conditions times four severities, plus the two sensor-failure rows. Bold marks the GRT input lower. CIs per cell are in the doc; the paired CIs on the next slides are the right way to compare.", tag="dev")


@reg("t2b", "s1")
def _(n, N):
    im, h = img("t_curves", 1696, "Chamfer in metres against severity per condition for C, R-GRT, C+R-CFAR and C+R-GRT (log scale)")
    h2 = min(h, 520)
    im, h = img("t_curves", round(1696 * h2 / h), "Chamfer in metres against severity per condition for C, R-GRT, C+R-CFAR and C+R-GRT (log scale)")
    cause = row(
        card("MEASURED", "Smoke S4: C+R-GRT 0.81 m, C+R-CFAR 2.36, C 3.30. Mud S4: 5.24 vs 3.66 vs 3.02. Rain S4: 2.11 vs 1.59 vs 1.97 (means of 3 folds).", TEAL, 25, grow=True),
        card("HYPOTHESIS · 我的猜測", "night 和 smoke 的模擬完全沒動 radar，所以密的 GRT map 撐得起 fusion；稀疏的 CFAR 輸入給得太少，網路只好繼續靠壞掉的 camera。rain 和 mud 是 radar 輸入自己被弄壞，結論就反過來。", ORANGE, 25, grow=True),
        card("NEXT (CPU)", "把 radar-only CFAR 也跑同樣 21 個 row，每個 fusion 才能跟自己的 radar 對照。", INK, 25, grow=True), gap=16, align="stretch")
    body = col(f'<div style="align-self:center">{im}</div>', cause, gap=14)
    return slide("t2b", "Test 2 · The curves: GRT fusion stays flat where the camera fails", body, n, N,
                 f"{TA_SRC}, “By condition, mean over the folds”. Reasons are hypotheses.",
                 "The same data as the table. Log-scale Chamfer against severity. Hypothesis about the dense versus sparse radar input is the phi story tested only on real night so far.", tag="dev", gap=10, pad_top=162)


# ===================================================================== Test 3
@reg("t3a", "s1")
def _(n, N):
    im, h = img("t_heat", 940, "Heatmap of C+R-GRT minus C+R-CFAR Chamfer per condition and severity, mean of three folds")
    ask = card("TEST 3 · ASKED (11/11)", "Main: the heatmap must not read “same sign on all folds” as evidence. Paired CIs were added (PR #25, merged 11/11).", TEAL, 24)
    ran = card("RAN · COST", "CPU, 0 GPU-h, stored per-frame records, paired 10 s block bootstrap (2,000 resamples), same weights for both series.", BLUE, 24)
    bad = card_list("62 OF 69 FOLD CELLS EXCLUDE 0; THE 7 THAT DO NOT", ["clean: fifth, central", "night S1: fifth, central", "snow S1: fifth, central", "mud S4: fifth"], ORANGE, 24)
    body = row(col(ask, ran, bad, width=640, gap=12), col(im, p("Mean of 3 folds, GRT minus CFAR, m. Hatched: fold-mean CI includes 0 (none here). † : at least one fold CI includes 0. All 23 fold-mean CIs exclude 0.", 24, MUT), width=980, gap=8), gap=40)
    return slide("t3a", "Test 3 · Paired GRT − CFAR: 62 of 69 fold cells exclude 0", body, n, N,
                 f"{TA_SRC}, “Paired difference: C+R-GRT minus C+R-CFAR” (PR #25). Fold-mean CI covers within-fold sampling only, not fold-to-fold variation.",
                 "Paired table. The seven cells whose fold CI includes 0 are the clean rows on fifth and central, night S1 and snow S1 on fifth and central, and mud S4 on fifth. A CI that includes 0 is not read as equality.", tag="dev")


@reg("t3b", "s1")
def _(n, N):
    im, h = img("spread", 1130, "Per-fold paired differences with CIs at severity S2 and S4 for five conditions")
    right = col(
        card("MEASURED", "三個 fold 的正負號一致，大小不一致。Smoke S4: −1.07 / −0.85 / −2.74 m (fifth / central / ptbreeze). Rain S4: +0.32 / +0.08 / +1.18. Mud S4: +0.03 / +3.16 / +1.55.", TEAL, 24),
        card("HYPOTHESIS · 我的猜測", "ptbreeze 是 bike trace，車速比兩個手持 fold 高，可能把每個效果都放大；CFAR 的 5-sweep 補償用的是 ASSUMED 的 radar-to-LiDAR frame，速度一高可能就不準。還沒測。", ORANGE, 24),
        card("NEXT (CPU)", "用存好的 pose 把每個 fold 依 ego speed 切開，再看 paired difference：3 到 10 倍的差距是不是速度造成的？", INK, 24), width=540, gap=12)
    body = row(col(im, p("Dots: fold differences with 95 % CI; hollow = CI includes 0. Diamond: mean of 3 folds.", 24, MUT), width=1130, gap=8), right, gap=26)
    return slide("t3b", "Test 3 · Same direction on every fold, very different size", body, n, N,
                 f"{TA_SRC}, paired table (plot parsed from it). Hypothesis about speed is not tested.",
                 "Forest plot of the paired differences at S2 and S4. The fold-mean CI in the doc covers within-fold sampling only, so the fold spread is shown here separately. ptbreeze is the only fold where clean C1 passed.", tag="dev")


# ===================================================================== Test 4
@reg("t4a", "s1")
def _(n, N):
    mb = D.metabev()
    rows = []
    for f in D.FOLDS:
        col_ = [x[f] if False else None for x in []]
    hdr = ["fold", "clean Δ vs C+R-CFAR [CI]", "mCE", "worst row (m)", "C2 rows", "camera absent", "radar absent"]
    for i, f in enumerate(D.FOLDS):
        pass
    r = D.metabev()
    # table rows are folds: keys fifth, central, ptbreeze
    rows = [[k] + [mn(c) for c in v] for k, v in r.items()]
    tbl = table(hdr, rows, [11, 26, 8, 14, 11, 15, 15], size=24)
    ask = card("TEST 4 · ASKED (11/07, protocol)", "Pre-registered secondary, reported whether or not C2 passes: does MetaBEV-style switched-modality training (camera only, radar only or both, 1/3 each) repair the C2 failures?", TEAL, 25)
    ran = card("RAN · COST", "C+R-GRT with MetaBEV training, 3 folds, seed 0; about 33 GPU-h planned (protocol estimate); PR #19 merged 11/11.", BLUE, 25)
    body = row(col(ask, ran, width=600), col(p("RESULT: worse than plain C+R-GRT on clean and on C2; far better when a sensor is missing", 27, weight=600), tbl, p("mCE against C+R-CFAR = 1 (lower is better). Camera and radar absent are Chamfer in metres.", 24, MUT), width=1060), gap=36)
    return slide("t4a", "Test 4 · MetaBEV secondary: C2 still fails", body, n, N,
                 f"{TA_SRC}, “Pre-registered secondary: MetaBEV” (PR #19).",
                 "MetaBEV secondary per fold. Clean is worse than CFAR by 0.115, 0.105 and 0.241 m. mCE 1.29, 1.40, 1.28. C2 rows 5, 3 and 6 of 21. Camera absent and radar absent are the best of the three columns.", tag="pre")


@reg("t4b", "s1")
def _(n, N):
    im, h = img("metabev", 940, "Bars of Chamfer for clean, camera absent and radar absent: C+R-GRT, C+R-CFAR and MetaBEV")
    right = col(
        card("MEASURED", "Mean of 3 folds: camera absent 0.56 m (MetaBEV) vs 1.00 (GRT) vs 1.73 (CFAR); radar absent 0.71 vs 2.80 vs 2.10; clean 0.63 vs 0.45 vs 0.48. On fifth, its follow-the-worse-sensor score at night S3 to S4 is 0.81 to 0.84, against 0.13 to 0.16 for plain GRT fusion.", TEAL, 24),
        card("HYPOTHESIS · 我的猜測", "Modality dropout 教網路「sensor 不見了怎麼辦」，沒教「sensor 還在但很爛怎麼辦」，所以夜裡它照樣跟著壞掉的 camera。clean 也要付代價。", ORANGE, 24),
        card("NEXT (GPU, needs OK)", "Dropout over degraded inputs（用 simulator 弄壞的 frame 來做 dropout），每個 run 約 11 到 13 GPU-h，你想測才做；plan 本來把「用 degraded data 訓練單一 sensor」排除在外。什麼叫 degraded 見下一張。", INK, 24), width=700, gap=12)
    body = row(col(im, p("Mean of 3 folds with 95 % CI.", 24, MUT), width=940, gap=8), right, gap=30)
    return slide("t4b", "Test 4 · MetaBEV trades clean accuracy for a missing sensor", body, n, N,
                 f"{TA_SRC} (“Mean over the folds”); phi from data_s4/results/v4_amend/controls.md (sbev.controls, fold fifth; not yet in a merged doc).",
                 "Bars parsed from the mean-over-folds table. The follow-the-failing-sensor score phi is from the Amendment A control output, fold fifth, MetaBEV column: 0.36 clean rising to 0.84 at night S4. The estimated GPU cost is from the protocol, not measured for a new run.", tag="pre")


@reg("t4c", "s1")
def _(n, N):
    rows = [
        ["Track A: C, C+R-CFAR, C+R-GRT", "<b>我們</b>。Simulator 把一個 clean frame 變成 condition × severity S1 到 S4（參數在 configs/degradation.yaml），只用在 test", "沒有。只用 clean frame 訓練，zero-shot 去測 21 個 row"],
        ["MetaBEV (test 4)", "<b>我們</b>決定整個 sensor 隨機消失（camera only、radar only、兩個都有，各 1/3）", "沒有看過壞資料，只看過「不見」，也不會被告知哪個不見"],
        ["Dropout over degraded inputs（提案，GPU）", "<b>我們</b>決定哪些 frame 被 simulator 弄壞、壞多少", "仍然沒有 label；網路只能從輸入本身猜自己被弄壞了沒"],
        ["Learned indicator（較早 protocol 的 gated head）", "<b>網路</b>自己估每個 cell 的 sensor 可靠度", "它是被訓練出來的，不是我們給的；Track A 沒用這個"],
    ]
    tbl = table(["Setting", "Who decides what is degraded", "Does the network get a label?"], rows, [24, 42, 34], size=23)
    ask = card("你的問題 · Po-Lin 11/11（留言）", "怎麼定義怎麼樣算 degraded？是我們自己幫它分，還是 network 要學習這個指標？", TEAL, 25)
    ans = card("MEASURED · 目前的做法", "Degraded 是 <b>benchmark 的定義</b>，不是模型的輸入：我們用 simulator 決定哪個 row 算壞、壞多少（S1 mild、S2 heavy、S3 violent、S4 extreme），結果才對得上。網路從頭到尾沒被告知。較早的 fusion head 只在 S2 到 S3 訓練、S4 留作測試（train_levels in degradation.yaml）；Track A 完全不用壞資料訓練。", BLUE, 24)
    hyp = card("HYPOTHESIS · 我的猜測", "要讓網路自己學「這個 sensor 現在不可靠」，它得有東西可以推：要嘛訓練時看過壞資料，要嘛輸入裡有品質訊號（例如測量 entropy）。Dropout over degraded inputs 測的就是前者；但 plan 把「用 degraded data 訓練單一 sensor」排除了，所以要 GPU 之前你得點頭。", ORANGE, 24)
    body = row(col(ask, ans, width=700, gap=12), col(tbl, hyp, width=980, gap=14), gap=36)
    return slide("t4c", "Test 4 · What counts as degraded: we decide, the network is never told", body, n, N,
                 "configs/degradation.yaml (levels, train_levels); docs/experiments.md Protocol v4 (clean-only training, MetaBEV switching); docs/designs/v4-amendment-strata.md. Answer to Po-Lin's comment on the previous slide.",
                 "Answer to the comment on slide 12. Degraded is defined by the simulator parameters per condition and severity; at test time only. The network never receives the severity. MetaBEV drops whole sensors; it is not trained on degraded frames. The learned-indicator row refers to the gated head of the earlier protocols; Track A does not use it.", tag="dev")


# ===================================================================== Test 5
@reg("t5", "s1")
def _(n, N):
    sc = D.seed_check()
    rows = [[mn(c) for c in r] for r in sc]
    tbl = table(["", "seed 0", "seed 1", "seed-to-seed difference"], rows, [52, 14, 14, 20], size=24)
    ask = card("TEST 5 · ASKED (protocol, run 11/10 to 11/11)", "Is the clean C1 gap larger than seed noise? Seed 1 of C+R-GRT and C+R-CFAR on fifth. Po-Lin 11/10: “繼續跑沒關係啊” and 11/11 “Yes, raise to 178”.", TEAL, 25)
    ran = card("RAN · COST", "2 training runs (GRT 12.7 GPU-h, assumed 10.5; CFAR about 11) plus forwards; approval raised to about 171, stop 178.", BLUE, 25)
    cause = col(
        card("MEASURED", "The clean gap (−0.001 m) is not larger than the largest seed-to-seed difference of one column (0.026 m). Seed 1 alone: C1 clean pass, mCE 0.929, C2 11 / 21. CFAR moved 0.026; GRT moved 0.001.", TEAL, 25),
        card("DECISION · Po-Lin 11/11", "你在這張的留言：「我现在觉得不用继续跑。Clean 的结果差不多就好了啊。」所以 seed 1 on central 和 ptbreeze（4 個 run，約 45 到 50 GPU-h）<b>不做</b>，dig-deeper 的清單也拿掉了。限制照舊：兩個 seed、一個 fold，沒辦法說 CFAR training 是不是比較吵。", PURPLE, 25), width=800, gap=12)
    body = row(col(ask, ran, width=800), col(p("RESULT", 26, weight=600), tbl, cause, width=800, gap=14), gap=36)
    return slide("t5", "Test 5 · Seed check on fifth: the clean gap is inside seed noise", body, n, N,
                 f"{TA_SRC}, “Seed check”; costs from main-handoff.md 11/10 to 11/11.",
                 "Seed check table. The clean C1 gap is about the same size as how much one column moves between seeds, so the clean C1 verdict (killed anyway) is not a claim that GRT is no better. One fold, two seeds.", tag="pre")


# ===================================================================== Test 6
@reg("t6a", "s2")
def _(n, N):
    im, h = img("rainnorm", 960, "Radar-only GRT minus CFAR Chamfer before and after the noise-floor normaliser, rain S3 and S4, three folds")
    ask = card("TEST 6 · ASKED (11/09)", "Why does GRT lose to CFAR in rain, and does a test-time per-range-bin noise-floor normaliser fix it? Does stacking GRT outputs (CFAR has 5 sweeps) close the gap? One of four CPU tasks Po-Lin approved 11/9.", TEAL, 24)
    ran = card("RAN · COST", "Explore lane, radar only, no Simple-BEV retraining, CPU, 0 GPU-h. Form and reference frozen on fifth, then central and ptbreeze (11/10). Branch bundled and deleted.", BLUE, 24)
    res = card("RESULT", "Stacking: no (clean gain at most 0.02 m; rain S3 with 5 frames at 20 Hz +0.089 [−0.009, +0.202]). Normaliser: rain S3 GRT beats CFAR on all 3 folds; S4 improves but stays behind; clean cost +0.023 / +0.030 / −0.012 m.", PURPLE, 24)
    body = row(col(ask, ran, res, width=720, gap=12), col(im, p("Radar-only GRT − CFAR (5 sweeps), m; negative = GRT ahead.", 24, MUT), width=960, gap=8), gap=36)
    return slide("t6a", "Test 6 · Rain normaliser: a baseline fixes rain S3, not S4", body, n, N,
                 "Notion “Explore: multi-frame GRT and the rain noise-floor normaliser” (414503add8a681e29af4fca34c87fdd3).",
                 "Numbers are from the Notion explore page (the branch was bundled). The reference for central and ptbreeze came from the same trace's clean validation frames, not strictly out-of-fold; central's clean cost 0.030 m excludes 0.", tag="exp")


@reg("t6s", "s2")
def _(n, N):
    im, h = img("rainsample", 1696, "One fold-fifth frame as a top-down fan: LiDAR ground truth, R-GRT clean and rain S3 stored maps at p above 0.5, and the normaliser probability maps for clean and rain S3")
    st = json.loads((HERE / "figs/rainsample.json").read_text())["mean_cells"]
    read = card("怎麼看這張圖", "同一個 fifth frame（row 10240）。左到右：LiDAR GT、clean 的 R-GRT、rain S3 的 R-GRT（兩張都是存好的 map，p > 0.5）、加 normaliser 後 clean 和 rain S3 的機率圖（亮黃 = 1）。這個 frame 是 2,727 個 scored row 裡「rain 比 clean 多出的 cell 數」取中位數的那張，不是挑過的。", TEAL, 23, grow=True)
    meas = card("MEASURED · DERIVED HERE", f"p > 0.5 的 map，rain S3 平均只剩 clean 的一半左右：{st['rain_s3']:,.0f} vs {st['clean']:,.0f} cells（GT {st['gt']:,.0f}；每 10 個 scored row 取 1 個，273 個 frame）。這個 frame 上約 6 m 的牆縮短了，右邊的 pole 不見；normaliser 的機率圖也變暗，牆從亮黃變淡綠。", BLUE, 23, grow=True)
    hyp = card("HYPOTHESIS · 我的猜測", "Simulated rain 不只是加雜訊：radome film 把真的物體回波壓低，GRT 的 confidence 掉下去，cell 就消失（Chamfer 兩個方向都變大：pred→GT 0.743 到 1.375，GT→pred 0.295 到 0.903 m）。Normaliser 拉得回被 clutter 抬高的底噪，拉不回被 film 壓低的訊號。注意：計分用的門檻低很多（prob ≥ 3/255），這張圖看的是 confidence 下降，不是計分的 cell。", ORANGE, 23, grow=True)
    body = col(f'<div style="align-self:center">{im}</div>', row(read, meas, hyp, gap=16, align="stretch"), gap=12)
    return slide("t6s", "Test 6 · One frame in rain S3: the map thins and dims", body, n, N,
                 "Figure: presentation/v4-catchup/make_rain_sample.py on data_s4 caches (CPU); Chamfer directions from the Explore tables (Notion 414503add8a681e29af4fca34c87fdd3).",
                 "Answer to the comment on the rain mechanism slide: a sample picture. Stored maps are at logit 0; the normaliser panels use the Explore probability output. Cell counts are only comparable within a pair. There is no CFAR rain panel: the CFAR rain cache is not stored, so it would need a CPU rerun.", tag="exp", pad_top=158, gap=10)


@reg("t6b", "s2")
def _(n, N):
    left = col(
        card("MEASURED（模擬的雨）", "Rain S3: volume clutter alone +0.29 m, the ASSUMED radome film alone about 0, both +0.65 m; path attenuation (ITU-R P.838-3) does nothing measurable. Side finding: radar-only CFAR gets better in rain (clean 1.123 to rain S3 0.958 m).", TEAL, 26),
        card("HYPOTHESIS · 我的猜測", "CFAR 在雨裡變好，是因為雨把它那些弱的 clutter 假警報洗掉了，不是因為它不怕訊號變弱。Noise-floor normaliser 只能處理被 clutter 抬高的底噪，處理不了 film 和 attenuation 把訊號壓低。", ORANGE, 26), width=830, gap=12)
    right = col(
        card("WHAT REAL RAIN SAYS · 真的雨呢", "No paper compares a learned raw-radar model with CFAR in real rain; the closest, K-Radar, shows a learned tensor model losing little (58.5 to 58.4 AP-BEV). The film term dominates S2 to S4 and has no rain-rate mapping，所以對真的雨只能寫「不知道」。", PURPLE, 26),
        card("NEXT", "(1) 把 normaliser 放進 C+R-GRT（要重訓，GPU）。(2) Gated normaliser（CPU）。(3) 錄一段真的小雨，這是唯一的直接測試（要你的時間和天氣）。Normaliser 是已知原理，只能放 baseline，不算 contribution。", INK, 26), width=830, gap=12)
    body = row(left, right, gap=36)
    return slide("t6b", "Test 6 · Why rain hurts GRT, and what real rain says", body, n, N,
                 "Notion “Explore: multi-frame GRT and the rain normaliser” (414503add8a681e29af4fca34c87fdd3); “Rain at 77 GHz: real evidence vs our simulator” (412503add8a681c99abed0f07fdec25d).",
                 "Mechanism from the Explore component ablation and the real-rain literature page. The film is ASSUMED and dominates rain S2 to S4. K-Radar is a different radar and task; do not over-read it.", tag="exp")


# ===================================================================== Test 7
@reg("t7a", "s2")
def _(n, N):
    im, h = img("selector", 940, "Dot chart of mCE per fold for C+R-GRT, the selector, the radar rule only, the camera rule only and the per-row oracle")
    ask = card("TEST 7a · ASKED (11/09)", "Track A's fusion loses to R-GRT in night S3 to S4 and smoke S2 to S4, and to C in mud S3 to S4. Can label-free per-frame signals pick C, R-GRT or C+R-GRT with thresholds from validation only?", TEAL, 22)
    ran = card("RAN · COST", "Explore, no training, CPU, 0 GPU-h, post hoc. v1 had a signal-convention bug found after the test; v2 was refit on validation (not blind).", BLUE, 22)
    res = card("RESULT（參考數字）", "Selector mCE 0.858 / 0.812 / 0.800 against 0.872 / 1.010 / 0.904 for C+R-GRT; worst row 5.324 vs 4.202 m (fifth, worse), 1.987 vs 5.347 (central), 4.295 vs 6.564 (ptbreeze). C1-style test vs CFAR holds on central and ptbreeze, not fifth.", PURPLE, 24)
    note = card("READING · Po-Lin 11/11", "你的留言：這個可以當參考，但<b>不要去學怎麼挑最好的 sensor</b>，也不要只拿挑出來的結果當成果；重點是它能學到什麼有用的資訊。所以下一張把 selector 降成診斷工具：數字只做對照，重點放在它用的訊號帶了什麼資訊。", ORANGE, 24)
    body = row(col(ask, ran, res, note, width=740, gap=10), col(im, p("mCE vs C+R-CFAR = 1; lower is better. Post hoc.", 24, MUT), width=940, gap=8), gap=26)
    return slide("t7a", "Test 7a · A per-frame sensor selector, kept as a reference", body, n, N,
                 "Notion “Explore: sensor selection without training” (413503add8a6817d8a85e4d885974e68), branch bundled 11/9.",
                 "Selector v2. The radar rule (GRT map mass below a threshold goes to camera) alone gives mCE 0.837, 0.829, 0.823; the camera-contrast rule alone hurts. Per-row oracle gap 0.087, 0.027, 0.071.", tag="exp")


@reg("t7b", "s2")
def _(n, N):
    left = col(
        card("MEASURED", "The radar rule (“the GRT map is dead”, send to C) does most of the work: alone mCE 0.837 / 0.829 / 0.823. The camera-contrast rule alone hurts (0.925 / 1.075 on fifth / central): it fires on mud frames too and routes them to a blocked radar. Gap to the per-row oracle: +0.087 / +0.027 / +0.071.", TEAL, 26),
        card("CAVEATS", "Night radar = clean by construction and smoke leaves the GRT map nearly unchanged (R-GRT 0.51 to 0.53 m), so routing to R-GRT wins there because the simulation does not touch the radar; not evidence about real fog or night. The radar threshold sits 9 to 14 % above the dead-map floor，所以數字只當參考。", ORANGE, 26), width=830, gap=12)
    right = col(
        card("HYPOTHESIS · 我的猜測", "「radar map 還活著嗎」這一行檢查，比 camera 品質訊號更有用，因為這個 benchmark 裡最慘的失敗是 radar 被擋住。這是<b>訊號</b>帶的資訊，不是一個要拿去贏的方法。", ORANGE, 26),
        card("NEXT (CPU)", "照你的方向：不比誰挑得準，改量每個訊號<b>帶了多少資訊</b>。(1) 每個訊號和「哪個 sensor 在這個 frame 比較好」的 AUC；(2) 把 radar-map 訊號放到 REAL night 和 day 的 map 上，看「dead map」會不會誤觸發；(3) 和 token probe（test 7b）比：訊號能看到的，token 裡是不是早就有。Selector 本身不當成果。", INK, 26), width=830, gap=12)
    body = row(left, right, gap=36)
    return slide("t7b", "Test 7a · What the selector signals carry", body, n, N,
                 "Notion “Explore: sensor selection without training” (413503add8a6817d8a85e4d885974e68).",
                 "Reading of the selector. The hypothesis is mine: nothing here tests it beyond the simulated rows.", tag="exp")


@reg("t7c", "s2")
def _(n, N):
    im, h = img("probe", 940, "Bars of pedestrian TPR at 1 percent FPR for six probes: position prior, occupancy max, occupancy MLP, decoder token linear, token part the occupancy cannot see, token MLP")
    ask = card("TEST 7b · ASKED (11/09)", "Po-Lin's idea: a LiDAR-like occupancy target may not be the best target for radar. Would fine-tuning on det-v1 or OpenBox labels let the radar see what LiDAR cannot?", TEAL, 24)
    ran = card("RAN · COST", "Explore, CPU probes and literature, no fine-tune, budget at most 1 GPU-h (none used). Probes trained on fifth, tested on central and ptbreeze (1,919 test positives, OpenBox labels).", BLUE, 24)
    res = card("RESULT: HALF RIGHT", "A linear probe on frozen decoder tokens finds pedestrians at 0.47 [0.43, 0.51] TPR at 1 % FPR against 0.18 to 0.23 for occupancy-side probes; class AUC 0.93 vs 0.74. Fine-tuning on these labels cannot beat the labelling sensor: both label sources need LiDAR points on the object.", PURPLE, 24)
    body = row(col(ask, ran, res, width=740, gap=12), col(im, p("Probe quality on frozen GRT features; higher is better.", 24, MUT), width=940, gap=8), gap=26)
    return slide("t7c", "Test 7b · The decoder token holds more than the occupancy map", body, n, N,
                 "Notion “Explore: radar representation, is a LiDAR-like target best for GRT?” (413503add8a681838e0ada7e85c3e3ff), branch bundled 11/9.",
                 "Probe table. Evidence is for a richer representation, not for radar seeing something LiDAR cannot. Pedestrian TPR at 1 % FPR is about six false patches per frame, so absolute numbers are low.", tag="exp")


@reg("t7e", "s2")
def _(n, N):
    rows = [
        ["1", "Probe more attributes on the <b>frozen</b> token: moving or stopped, vehicle type, radial velocity", "token 裡本來就有、occupancy 卻丟掉的屬性有哪些", "CPU (token cache on fifth exists; other folds to check)", "new"],
        ["2", "Look inside the token: PCA or clustering of tokens at person, car and clutter cells, drawn as an image", "哪些方向把「人」和 clutter 分開，和 occupancy 那個方向一不一樣", "CPU, same cache", "new"],
        ["3", "R-tok: a head on frozen tokens, per-class outputs", "第一個「不是 LiDAR-like 的 target」，但 label 還是從 LiDAR 來", "at most 6 GPU-h (est. ~3.5)", "approved, waits freeze"],
        ["4", "Unfreeze the decoder, then redo steps 1 and 2 before vs after", "fine-tune 之後 token 多學了什麼，就是 radar 自己找到的 representation", "not estimated; needs OK (rule 7)", "NO-GO before 12/7"],
        ["5", "Independent GT: a person walking behind a parked car", "唯一能證明 radar 看得到 LiDAR 看不到的東西", "Po-Lin's hours", "pending his decision"],
    ]
    tbl = table(["#", "Step", "What we would see", "Cost (estimate)", "State"], rows, [4, 32, 32, 18, 14], size=22)
    ask = card("你的問題 · Po-Lin 11/11（留言）", "Probe 很有幫助。解凍之後，能不能看到它真的學到什麼？搞不好會發現比 LiDAR-like 更好的 radar representation？", TEAL, 24)
    why = card("HYPOTHESIS · 我的猜測", "「看見 token 學了什麼」和「證明 radar 比 LiDAR 看得多」是兩件事。前者用 probe 和 PCA 就能做，不用解凍，也不用新 label，先做 1 和 2。後者做不到：fine-tune 的 label（det-v1 teacher、OpenBox）都要 LiDAR 點打在物體上，所以最多學到「LiDAR 看得到的東西的更好 radar 版」，要證明更多得靠 5。", ORANGE, 24)
    body = row(col(ask, why, width=640, gap=12), col(p("從便宜到貴：一步一步看 token（步驟 1、2、4 是新提案，沒有一個已排進 queue）", 26, weight=600), tbl, width=1040, gap=10), gap=36)
    return slide("t7e", "Test 7b · Could we see what unfreezing learns? Cheapest looks first", body, n, N,
                 "Notion radar-representation page (413503add8a681838e0ada7e85c3e3ff) for the probe and label-source finding; main-handoff.md (R-tok approval, unfreeze NO-GO); costs are estimates.",
                 "Answer to the comment on the probe slide. Steps 1 and 2 are new CPU ideas from this deck. The claim that both label sources need LiDAR points on the object is from the Explore page. Unfreezing was ruled NO-GO before 12/7 by the plan; any GPU cost here needs approval.", tag="exp", pad_top=170)


@reg("t7d", "s2")
def _(n, N):
    left = col(
        card("MEASURED", "Radar energy at objects the occupancy target omits (AUC 0.81 GRT, 0.75 CFAR, pedestrians; 0.85 / 0.68 vehicles), but they are objects with LiDAR returns just outside the band. One radar frame gives pedestrian radial velocity matching two-frame tracking (Pearson 0.54 [0.44, 0.61]). 7.5 % of pedestrian and 16.5 % of vehicle boxes have no band cell within 0.5 m.", TEAL, 25),
        card("HYPOTHESIS · 我的猜測", "GRT 的 decoder 裡有 class、motion 這類屬性，被 threshold 成 occupancy 的時候丟掉了。要證明 radar 看得到 LiDAR 看不到的東西，只有獨立的 GT 才行。", ORANGE, 25), width=830, gap=12)
    right = col(
        card("有結果嗎？ 還沒有。", "<b>R-tok</b>（frozen token 上的 head）：GO，11/9 核准、最多 6 GPU-h（估約 3.5）。tmux <b>rtok_s0</b> 的 log 到 11/11 08:55 還在「waiting for the det-gt-v1-dev freeze」，沒有訓練、沒有分數。11/9 在 fifth 只跑過一次 smoke（確認 pipeline 通，不是結果，不引用數字）。Freeze 預計 11/14 左右，要等你的 label queue 和 audit。解凍 decoder：NO-GO before 12/7。", PURPLE, 24),
        card("NEXT (Po-Lin's hours)", "The capture that gives independent GT: a person walking behind a parked car, tape-marked waypoints (Scheiner-style), before 11/20. Still pending his decision.", INK, 25), width=830, gap=12)
    body = row(left, right, gap=36)
    return slide("t7d", "Test 7b · R-tok: no result yet; an independent capture is the open item", body, n, N,
                 "Notion radar-representation page (413503add8a681838e0ada7e85c3e3ff); main-handoff.md (R-tok approval, status).",
                 "Sub-answers of the explore plus the status from the handoff. R-tok waits for the frozen det-v1 labels.", tag="exp")


# ===================================================================== Test 8
@reg("t8a", "s3")
def _(n, N):
    ask = card("TEST 8 · ASKED (11/10)", "Research reframe: from “does GRT win?” to <b>“when is learned radar worth it?”</b> C1 and C2 stay KILL. Po-Lin: “Approve amend” (11/10), then “All 3 folds, ~65” (11/11).", TEAL, 24)
    rule = card("THE PRE-REGISTERED RULE", "Per cell, AP(GRT) − AP(CFAR) with a paired CI against a 0.05 AP margin (ASSUMED): <b>good enough</b> (upper bound below 0.05), <b>GRT needed</b> (lower bound at least 0.05), else <b>unresolved</b>. Tables: class × distance (clean), VRU-near × motion (clean), class × condition (S1 to S4 pooled). Dev folds only.", PURPLE, 24)
    rows = [
        ["Motion labels + unknown share", "CPU", "<b>done</b> (slide " + no("t8b") + ")"],
        ["In-sample check for P2 heads", "CPU", "<b>done</b>: P2 dropped (slide " + no("t8b") + ")"],
        ["No-sensor prior row; follow-the-failing-sensor", "CPU", "<b>done</b> (slide " + no("t8c") + ")"],
        ["Latency / compute", "0.10 GPU-h", "<b>done</b>, PR #22 (slide " + no("t8d") + ")"],
        ["Strata scorer", "CPU", "merged, PR #21; no AP yet"],
        ["C+R-RA, 3 folds (no CFAR, no learning)", "about 58 GPU-h", "<b>running</b>; line 65"],
        ["CFAR 1 sweep, fifth", "about 11 GPU-h", "<b>running</b>"],
        ["R-CFAR / R-GRT box heads, strata AP", "about 2 to 4", "<b>pending</b>: waits for det-v1 freeze"],
    ]
    tbl = table(["Control", "Cost", "Status (11/11)"], rows, [42, 25, 33], size=23)
    body = row(col(ask, rule, width=640, gap=12), col(p("What was added, and where it stands", 26, weight=600), tbl, p("No RA, CFAR-1 or strata number exists yet; nothing below is a result.", 24, ORANGE), width=1020, gap=10), gap=36)
    return slide("t8a", "Test 8 · Amendment A: from “does GRT win?” to “when is it worth it?”", body, n, N,
                 "docs/designs/v4-amendment-strata.md; docs/v4-amend-progress.md; docs/designs/v4-ra-freeze.md; main-handoff.md for status and costs (estimates).",
                 "Amendment A summary and status. RA, CFAR-1 and the box heads are running or waiting: no numbers are shown. The RA chain is fifth then central then ptbreeze on GPU 3, projected 62 to 63 GPU-h inside the line of 65. The 0.05 AP margin is ASSUMED, sized from the B2 target spread.", tag="pend")


@reg("t8b", "s3")
def _(n, N):
    mt = D.motion_table()
    rows = []
    for cell in ("vru near", "vru far", "vehicle near", "vehicle far"):
        rows.append([cell] + [f"{mt[(f, cell)][1]} % of {mt[(f, cell)][0]}" for f in D.FOLDS])
    tbl = table(["cell", "fifth", "central", "ptbreeze"], rows, [28, 24, 24, 24], size=24)
    ins = [["fifth", "44,793", "18,714", "100 %"], ["central", "44,421", "18,714", "100 %"], ["ptbreeze", "43,215", "18,714", "100 %"]]
    tbl2 = table(["fold", "fusion train + val frames", "head rows", "head rows in fusion training"], ins, [16, 28, 20, 36], size=24)
    left = col(card("MOTION LABELS · ASKED", "Is there enough motion information to stratify by moving / stopped? From OpenBox boxes at t−5 to t+5 plus ego pose, never radar Doppler. Det-v1 candidate boxes, before Claude / Po-Lin labelling.", TEAL, 24),
               p("Unknown share per cell", 25, weight=600), tbl,
               card("MEASURED", "VRU-near unknown share is 37 % (fifth), 50 % (central), 49 % (ptbreeze): above the registered 40 % on central and ptbreeze, so Table B is descriptive there. Far cells have 59 to 89 % unknown.", TEAL, 24), width=830, gap=10)
    right = col(card("IN-SAMPLE CHECK · ASKED", "Heads on a fusion map (P2) are only fair if their training rows are not the fusion model's training frames.", TEAL, 24),
                tbl2,
                card("MEASURED", "Overlap is total on every fold, so any P2 head would be in-sample: <b>P2 not run</b> (numbers only, no outcome words). P1 (radar-only heads) is unaffected.", TEAL, 24),
                card("NEXT (needs OK)", "The Chamfer gap between in-sample and held-out fusion frames was not measured; it needs fusion forwards on training frames. Worth doing only if a numbers-only P2 matters.", INK, 24), width=830, gap=10)
    body = row(left, right, gap=36)
    return slide("t8b", "Test 8 · Pre-score checks: motion labels and the in-sample check", body, n, N,
                 "docs/v4-amend-progress.md sections 1 and 2 (merged); counts are provisional candidate boxes.",
                 "Two checks the amendment required before any AP stratum. Motion unknown share is high because tracks are short or broken at range. The in-sample overlap is 100 percent on every fold, so P2 was dropped under section 6.", tag="pre")


@reg("t8c", "s3")
def _(n, N):
    prior = [["fifth", "1.793", "R-GRT mud S3, S4"], ["central", "1.250", "R-GRT mud S4"], ["ptbreeze", "2.031", "R-GRT mud S3, S4; C+R-GRT mud S4"]]
    tbl = table(["fold", "no-sensor prior (m)", "rows above the empty map (5.59 m)"], prior, [18, 28, 54], size=24)
    phi = [["fifth, night S3 / S4", "0.13 / 0.16", "0.81 / 0.84"], ["fifth, smoke S3 / S4", "0.04 / 0.05", "0.64 / 0.76"], ["fifth, mud S3", "0.53 (follows worse)", "n/a"], ["REAL night (primary)", "0.18 [0.15, 0.22]", "CFAR fusion 0.59 [0.54, 0.63]"]]
    tbl2 = table(["row", "C+R-GRT φ", "MetaBEV φ / CFAR φ"], phi, [34, 33, 33], size=24)
    left = col(card("PRIOR ROW · ASKED", "Is R-GRT in heavy mud worse than outputting nothing? The prior is the scoreboard's fixed map; the empty map scores 5.59 m.", TEAL, 24), tbl,
               card("MEASURED", "Yes: R-GRT is above the empty map on mud S3 to S4 (fifth, ptbreeze) and mud S4 (central). Every Simple-BEV column stays below it except C+R-GRT on ptbreeze mud S4.", TEAL, 24), width=830, gap=10)
    right = col(card("φ · FOLLOW THE FAILING SENSOR", "φ = 0 follows the better single sensor, 1 the worse; frames with |e_C − e_R| below 0.2 m excluded (ASSUMED). A row “follows the worse” if the CI lower bound is above 0.5.", TEAL, 24), tbl2,
                card("MEASURED / GAP", "Plain GRT fusion φ stays near 0.04 to 0.18 except mud S3 (0.53). In simulation only the GRT and MetaBEV columns were computed; CFAR φ exists only on real night.", ORANGE, 24), width=830, gap=10)
    body = row(left, right, gap=36)
    return slide("t8c", "Test 8 · Controls: worse than nothing in mud; who the fusion follows", body, n, N,
                 "data_s4/results/v4_amend/controls.md (sbev.controls; CPU; not yet in a merged doc); docs/v4-realworld-results.md for REAL phi.",
                 "Two Amendment A controls. They come from the controls output in data_s4, not from a merged doc: flag when quoting. Mean phi with CI per row is in that file; CFAR phi in simulation was not computed.", tag="pre")


@reg("t8d", "s3")
def _(n, N):
    im, h = img("latency", 1000, "Median milliseconds per frame for C, C+R-GRT, C+R-CFAR, GRT-small on the GPU and CFAR-CASO and the RA FFT on one CPU core")
    ask = card("LATENCY · ASKED", "The cost axis of “worth it”: what does each radar path cost per frame?", TEAL, 24)
    ran = card("RAN · COST", "0.10 GPU-h on GPU 0 (RTX A6000) and one CPU core; 1,000 timed frames after 50 warm-up, batch 1; PR #22.", BLUE, 24)
    res = card("MEASURED", "The camera network dominates GPU time (about 30 ms); GRT-small adds 14.9 ms; CFAR-CASO is 652.6 ms and the RA FFT 262.3 ms on one core (JAX, unoptimised). C+R-GRT and C+R-RA are the same network (30.6 ms).", PURPLE, 24)
    nx = card("CAVEAT", "This server only; says nothing about embedded targets. The 5-sweep accumulation of C+R-CFAR and disk reads are not timed.", ORANGE, 24)
    body = row(col(ask, ran, res, nx, width=640, gap=10), col(im, width=1000), gap=40)
    return slide("t8d", "Test 8 · Latency and compute", body, n, N,
                 "docs/v4-amend-progress.md section 4 (PR #22, merged 11/11); data in data_s4/results/v4_amend/latency/.",
                 "Per-frame medians. CPU numbers are for one core and unoptimised JAX, so they are reference only, not a statement that CFAR is slower in deployment.", tag="pre")


# ===================================================================== Test 9
@reg("t9a", "s4")
def _(n, N):
    rows = [["A. camera DiD [C − R-GRT]_night − _day", "+1.26 [+0.96, +1.61]", "+0.84 / +1.39"],
            ["B. [C+R-GRT − C+R-CFAR] at night, paired", "−0.58 [−0.70, −0.46]", "−0.20 / −0.38"],
            ["C. B_night − B_day", "−0.78 [−0.97, −0.61]", "−0.20 / −0.38"]]
    tbl = table(["Statistic (Chamfer, m)", "REAL (primary windows)", "Simulated, fifth S3 / S4"], rows, [50, 28, 22], size=24)
    ask = card("TEST 9 · ASKED (11/11)", "Does the simulated pattern appear on real data? Po-Lin recorded 5 captures (3 day 10/29, dusk 11/03, night 11/05). Main: no labels first; score against our own LiDAR GT. Po-Lin confirmed the indoor windows: “Yes, they're right”.", TEAL, 24)
    ran = card("RAN · COST", "Fold-fifth checkpoints, seed 0, thresholds unchanged; 0.57 GPU-h (line stop 2). Pre-registration PR #20 merged before any score; results PR #23.", BLUE, 24)
    body = row(col(ask, ran, width=640, gap=12), col(p("RESULT: verdict “reproduce”, also on the sensitivity set and the yaw-matched day maps", 27, weight=600), tbl, p("Night: 588 frames, 51 blocks of 10 s. One capture, one statement about it, not about night in general. A = camera difference-in-differences; C = how much more GRT gains at night than in the day.", 24, MUT), width=1020, gap=12), gap=36)
    return slide("t9a", "Test 9 · Real-world captures: night reproduces the simulated pattern", body, n, N,
                 "docs/v4-realworld-results.md, “Verdict” (PR #20, #23); docs/designs/v4-realworld.md (pre-registration).",
                 "Pre-registered verdict from section 5 of the design. Statistic B does not use the day at all and is the cleanest. All three statistics have CIs excluding 0 and larger effects than in simulation.", tag="real")


@reg("t9b", "s4")
def _(n, N):
    im, h = img("t_real", 860, "Grouped bars of Chamfer on real captures: day, dusk and night for C, R-GRT, C+R-CFAR and C+R-GRT")
    right = col(
        card("MEASURED (REAL)", "At night GRT fusion beats CFAR fusion by 0.58 m on the same frames; R-GRT is better at night (0.58) than in the day (1.08, different routes). <b>The day radar is weak</b>: 1.08 m vs 0.51 on fifth clean, and on the day windows CFAR fusion beats GRT fusion (+0.20 [+0.07, +0.36]).", TEAL, 23),
        card("MEASURED (REAL)", "C2 fails at night: GRT fusion is 0.13 [0.08, 0.19] m worse than R-GRT alone, CFAR fusion 0.71 m. φ at night: CFAR fusion 0.59 [0.54, 0.63] (above both sensors on 21 % of kept frames), GRT fusion 0.18 [0.15, 0.22] (3 %).", TEAL, 23),
        card("HYPOTHESIS", "Why the day radar is weak is not known: routes differ, and the yaw-matched maps did not help (1.121 vs 1.082), so the 3.5° mount difference is not it. Plausibly more static clutter on the day route.", ORANGE, 23),
        card("NEXT", "Second night route and a day repeat on the night route (Po-Lin's hours); RA and CFAR-1 add-on after their fifth runs (about 0.1 GPU-h each, labelled).", INK, 23), width=800, gap=10)
    body = row(col(im, p("Chamfer (m) with 95 % CI, primary windows; REAL captures.", 24, MUT), width=860, gap=8), right, gap=30)
    return slide("t9b", "Test 9 · What to read with the verdict: weak day radar, C2 fails at night", body, n, N,
                 "docs/v4-realworld-results.md, “What to read with the verdict”; docs/results/v4-realworld-report.md. Reasons marked hypothesis are untested.",
                 "Caveats section of the real-world results. The weak day radar means part of A and C is the day side; B is the cleanest. Phi values are from the Amendment A control on the real captures.", tag="real")


@reg("t9c", "s4")
def _(n, N):
    im, h = img("real_night_frame_crop", 1696, "One real night frame: camera image, LiDAR ground truth, radar-only GRT, camera plus radar with CFAR and GRT inputs, in source mode and error mode")
    body = col(im, p("Radar alone is best on this frame (0.37 m); GRT fusion (1.00 m) beats CFAR fusion (1.39 m) but not radar alone, as in the night means. Camera alone 1.14 m. Row chosen by a rule fixed before rendering: the primary-window row closest to the night median of GRT-fusion minus CFAR-fusion (−0.40 m over 588 rows).", 26), gap=12)
    return slide("t9c", "Test 9 · One REAL night frame", body, n, N,
                 "docs/figures/v4-realworld/v4_realworld_night.png (PR #24, #26), cropped; day frame in the oral deck backup.",
                 "The frame rule was fixed before rendering. Source mode: ground truth black, cells coloured by the single sensors that predict them. Error mode: grey-teal predicted with LiDAR within 0.5 m, orange no LiDAR near, black missed.", tag="real", pad_top=160, gap=10)


# ===================================================================== Test 10
@reg("t10a", "s4")
def _(n, N):
    im, h = img("agree", 1100, "Stacked bars of metric agreement between Chamfer and F at 0.5 m for Track A fold cells, fold means and real-world windows")
    ask = card("TEST 10 · ASKED (11/11)", "On the real-world day means, Chamfer and F@0.5 seemed to disagree. Po-Lin: “Yes, add F CIs”.", TEAL, 24)
    ran = card("RAN · COST", "CPU, 0 GPU-h, stored records, same resampling weights; PR #27 merged 11/11. Chamfer stays the registered primary; no verdict changes. Labelled added after readout.", BLUE, 24)
    res = card("RESULT", "No cell has Chamfer and F@0.5 favouring opposite methods with both CIs excluding 0: Track A 54 agree, 0 disagree, 8 Chamfer only, 4 F only, 3 neither; all 23 fold-mean cells agree. Real primary: 8 / 0 / 3 / 0 / 1 of 12.", PURPLE, 24)
    body = row(col(ask, ran, res, width=560, gap=12), col(im, p("Cells where only one metric’s CI excludes 0 are Chamfer 8 times, F 4 times (Track A); Chamfer 3 times, F 0 (real).", 24, MUT), width=1100, gap=8), gap=36)
    return slide("t10a", "Test 10 · F@0.5 and Chamfer rarely disagree in a resolved way", body, n, N,
                 f"{TA_SRC}, “Paired difference in F@0.5” and “Metric agreement” (PR #27); docs/results/v4-realworld-f05-report.md.",
                 "Agreement counts parsed from the merged tables. The seven Track A cells whose Chamfer CI includes 0 are the four F-only cells plus the three neither cells.", tag="added")


@reg("t10b", "s4")
def _(n, N):
    pairs = D.real_pairs()
    rows = [[mn(r[0] if r[1] in ("night - day", "night") and r[0][:2] in ("A.", "B.", "C.") else f"{r[1]}: {r[0]}"), mn(r[2]), mn(r[3]), r[4].replace("(", "").replace(")", "")] for r in pairs]
    tbl = table(["statistic / pair", "Chamfer (m) [CI]", "F@0.5 [CI]", "agreement"], rows, [38, 22, 22, 18], size=22)
    body = col(tbl, p("Primary windows. “a − b”: negative Chamfer or positive F favours a. Day C+R-GRT vs C+R-CFAR is the case that looked like a split: ahead for CFAR in both metrics, but only the Chamfer CI excludes 0.", 24, MUT), gap=10)
    cause = card("HYPOTHESIS · 我的猜測", "Chamfer 會被遠處、離群的 cell 拉動，F@0.5 的 0.5 m 門檻看不到這些，所以 Chamfer 分得出的差異 F 分不出；目前沒有哪個分得出的 case 是反方向。還沒測。", ORANGE, 24)
    return slide("t10b", "Test 10 · The real-world pairs in both metrics", col(body, cause, gap=10), n, N,
                 "docs/results/v4-realworld-f05-report.md (primary windows, PR #27). Hypothesis not tested.",
                 "Twelve cells: A, B, C and three pairs per condition. B is counted twice because it equals the night C+R-GRT minus C+R-CFAR cell.", tag="added", pad_top=166, gap=10)


# ===================================================================== Test 11
@reg("t11", "s4")
def _(n, N):
    left = col(
        card("DET-V1 LABELS · WHERE IT STANDS", "Yihao failed the gold gate (6 of 10): his batches are void. Plan: Po-Lin's label queue page, then audits, then a freeze about 11/14. If not frozen by the end of 11/15, B2 runs on provisional labels (labelled, recomputed at the freeze).", ORANGE, 26),
        card("WHAT IT BLOCKS", "B2 heads and the strata AP of Amendment A; the Table 5 detection rows; R-tok (#15, waits for the freeze). No detection AP exists on a frozen label set yet.", INK, 26), width=830, gap=12)
    right = col(
        card("REAL-WORLD DETECTION · ASKED (11/11)", "Po-Lin asked for a qualitative look: do the existing radar-only box heads give sensible boxes on the real captures? Done as PR #28: next two slides, no AP.", TEAL, 26),
        card("STILL PENDING", "Any detection score on real data: it needs the frozen det-v1 labels and a capture LiDAR teacher audit (teacher boxes about 0.5 GPU-h, a Claude pass and Po-Lin's audit); radar-only P1 heads after B2. An estimate goes to Po-Lin after B2.", PURPLE, 26), width=830, gap=12)
    body = row(left, right, gap=36)
    return slide("t11", "Test 11 · det-v1 labels: pending", body, n, N,
                 "main-handoff.md (det-v1 lane; 11/11 real-world detection). No numbers.",
                 "The label freeze date is a plan, not a fact. The qualitative look at real captures is on the next two slides.", tag="pend")


@reg("t11b", "s4")
def _(n, N):
    im, h = img("detqual_picks", 900, "Contact sheet: six real frames chosen from the teacher's VRU boxes, camera image with projected teacher boxes and a bird's-eye view with GRT map, CFAR points, teacher boxes and both heads' boxes")
    ask = card("ASKED (11/11)", "Po-Lin: what do the existing radar box heads output on my captures, before B2? No AP.", TEAL, 24)
    ran = card("RAN · COST", "30 frames: 8 day, 4 dusk, 12 night (evenly spaced) plus 6 teacher picks; rule fixed before any teacher or head output. VoxelNeXt LiDAR teacher (provisional, unaudited), legacy and B2 R heads unchanged. 0.14 GPU-h; PR #28.", BLUE, 24)
    warn_ = warn("Qualitative, no AP, provisional VoxelNeXt teacher. B2 boxes drawn at the legacy thresholds.", 24)
    body = row(col(f'<div>{im}</div>', p("Teacher-picks sheet: black = teacher, red = legacy head, dashed orange = B2 head, grey = GRT map, blue = CFAR points. Forward is up (metres).", 24, MUT), width=900, gap=8), col(ask, ran, warn_, width=760, gap=12), gap=36)
    return slide("t11b", "Test 11 · Real-world detection, qualitative: the six richest frames", body, n, N,
                 "docs/figures/v4-realworld/det-qual/ (sheet_teacher_picks.png and README, PR #28); day, dusk and night sheets are in the same folder.",
                 "Six rows picked from the teacher VRU boxes within 10 m, before either head ran. Left camera, right BEV. Day, dusk and night sheets (8, 4, 12 evenly spaced rows) are in the same folder.", tag="QUALITATIVE, NO AP", pad_top=160)


@reg("t11c", "s4")
def _(n, N):
    rows = [["day, 8 even", "8 / 8", "0 / 2", "0 / 5"], ["dusk, 4 even", "5 / 0", "1 / 0", "0 / 1"], ["night, 12 even", "7 / 3", "0 / 3", "0 / 1"], ["teacher picks, 6", "39 / 0", "2 / 1", "2 / 0"]]
    tbl = table(["frames", "teacher VRU / veh", "legacy VRU / veh", "B2 VRU / veh"], rows, [31, 23, 23, 23], size=24)
    left = col(p("Box counts (descriptive, no matching)", 26, weight=600), tbl,
               card("MEASURED", "59 teacher VRU boxes against 5 head VRU boxes over 30 frames; only the person within about 2 m is found. Some close parked cars are found. A few ghost vehicle boxes sit on strong GRT returns. Night looks like day for radar-only heads.", TEAL, 25), width=830, gap=12)
    right = col(
        card("HYPOTHESIS（main 提的）→ 已測", "BEV 圖上 teacher 在 3 到 10 m 的 VRU 那邊，GRT 的機率圖看起來是空的，所以問題可能出在 GRT 的 map，不是 head。PR #29 用存好的 map 測了（CPU）：<b>部分被推翻</b>，看下一張。", ORANGE, 25),
        card("CAVEATS", "30 frames and no AP; labels are a provisional VoxelNeXt teacher, unaudited; 5 night LiDAR frames had too few voxels (recorded with no boxes); the night route is a different route.", PURPLE, 25), width=830, gap=12)
    body = row(left, right, gap=36)
    return slide("t11c", "Test 11 · Real-world detection: the heads find 5 of 59 people", body, n, N,
                 "docs/figures/v4-realworld/det-qual/README.md and counts.json (PR #28). Qualitative, provisional labels.",
                 "Counts from the README table. The hypothesis in the BEV panels is main's observation; the test is on the next slide.", tag="QUALITATIVE, NO AP")


@reg("t11d", "s4")
def _(n, N):
    im, h = img("grt_vru", 1250, "In-box maximum of GRT probability at VRU boxes at 2-5, 5-10 and 10-22.4 metres for fifth and the three real conditions, with the head level at 0.79 and 0.5")
    rows = [["2 to 5 m", "92", "83", "28"], ["5 to 10 m", "157", "95", "33"], ["10 to 22.4 m", "352", "53", "12"]]
    tbl = table(["range (fifth)", "teacher VRU", "GRT ≥ 0.5", "and a head box"], rows, [31, 23, 23, 23], size=23)
    left = col(card("ASKED (11/11)", "Po-Lin: “Yes, run it”: is GRT's map empty at the VRUs the R heads miss? CPU, stored maps, 0 GPU-h; PR #29.", TEAL, 23),
               tbl, p("Legacy R head boxes within 1 m of a teacher VRU on fifth (2,725 test rows).", 23, MUT), width=700, gap=8)
    right = col(
        card("MEASURED (PARTLY REFUTED)", "2 to 10 m: the map is not empty. At 3 to 10 m the median in-box max is 0.73 on the captures (648 boxes) and 0.70 on fifth (222); 67 % and 69 % reach 0.5, 10 to 14 times the background; at 2 to 5 m the median is at least 0.93. Yet where the map is at least 0.5 the head has a box for 28 of 83 (2 to 5 m) and 33 of 95 (5 to 10 m): the head fires only at map about 0.79. Beyond 10 m the map is empty (median 0.02 to 0.11). Real is close to fifth.", TEAL, 23),
        card("HYPOTHESES · NEXT · 我的猜測", "Head：它分不出「人」和 clutter 的 blob；可能要 Doppler 或 multi-frame 輸入，或校正 threshold。遠處：10 m 以外 map 本身是空的（RCS 低、被遮、20 到 34 % 的遠處 VRU 在 GT 裡連一個 cell 都沒有），要換 target 或更細的 range resolution。都還沒測。", ORANGE, 23), width=960, gap=8)
    body = col(f'<div style="align-self:center">{im}</div>', row(left, right, gap=30, align="stretch"), gap=8)
    return slide("t11d", "Test 11 · At 2 to 10 m the map is not empty: the head is the bottleneck", body, n, N,
                 "docs/results/v4-realworld-grt-vru.md and .png (PR #29, realworld/grt_vru.py). Descriptive; provisional VoxelNeXt labels; explanations not tested.",
                 "Result of the test of main's hypothesis. The head level 0.79 is the 10th percentile of the heads input maximum within 0.5 m of the legacy head's 106 VRU detections on fifth. Beyond 10 m the measurements are consistent with the hypothesis. Real captures and fifth are close at every range, so no domain shift in the map at VRUs.", tag="DESCRIPTIVE · PROVISIONAL", pad_top=158, gap=8)


# ===================================================================== Latest tables
@reg("tab1", "s5")
def _(n, N):
    t = D.fold_chamfer_f()
    ce = D.fold_mce()
    sf = D.sensor_failure()
    cols = [("C", "C (Simple-BEV, camera only)"), ("R-GRT", "R-GRT (GRT map thresholded)"), ("C+R-CFAR", "C+R-CFAR (Simple-BEV, radar meta path, 5 sweeps)"),
            ("C+R-GRT", "C+R-GRT (Simple-BEV, GRT map)"), ("MetaBEV", "C+R-GRT, MetaBEV switched-modality training (secondary)")]
    rows = []
    for f in D.FOLDS:
        cd, fm, mc = [f"<b>{f}</b>", "clean Chamfer (m)"], ["", "clean F@0.5"], ["", "mCE (CFAR = 1)"]
        for k, ck in cols:
            if k == "MetaBEV":
                a, b = sf[f][ck]["clean"].split(" / ")
                cd.append(a), fm.append(b)
            else:
                cd.append(f"{t[f]['cd']['clean'][k]:.3f}"), fm.append(f"{t[f]['f']['clean'][k]:.3f}")
            mc.append(f"{ce[f][ck]['mce']:.3f}")
        rows += [cd, fm, mc]
    tbl = table(["fold", "metric", "C", "R-GRT", "C+R-CFAR", "C+R-GRT", "MetaBEV"], rows, [11, 25, 12, 12, 14, 13, 13], size=24)
    body = col(tbl, p("mCE of C and R-GRT are listed for reading (R-GRT is a single sensor). C+R-GRT: mCE 0.872 / 1.010 / 0.904, worst rows 4.202 / 5.347 / 6.564 m.", 24, MUT), gap=8)
    return slide("tab1", "Latest tables · Track A per fold: clean Chamfer, clean F@0.5, mCE", body, n, N,
                 f"{TA_SRC} (master 4e8f93b), per-fold Chamfer, F@0.5, CE/mCE and sensor-failure tables. Seed 0, development folds, simulated rows for mCE.",
                 "Table parsed from the per-fold sections. The MetaBEV clean Chamfer and F come from its row of the sensor-failure table. mCE is against C+R-CFAR, over the five conditions.", tag="dev", pad_top=166, gap=10)


@reg("tab2", "s5")
def _(n, N):
    rm = D.real_means()
    t = D.fold_chamfer_f()
    sf = D.sensor_failure()["fifth"]
    keys = [("sbev_c", "C"), ("rgrt", "R-GRT"), ("sbev_cfar", "C+R-CFAR"), ("sbev_grt", "C+R-GRT"), ("sbev_grt_md", "MetaBEV")]
    ref = ["fifth clean (reference)"]
    for k, lab in keys:
        if lab == "MetaBEV":
            a, b = sf["C+R-GRT, MetaBEV switched-modality training (secondary)"]["clean"].split(" / ")
            ref.append(f"{a} / {b}")
        else:
            ref.append(f"{t['fifth']['cd']['clean'][lab]:.3f} / {t['fifth']['f']['clean'][lab]:.3f}")
    rows = [ref]
    for w in ("day", "dusk", "night"):
        r = [f"<b>{w}</b> ({rm[w]['frames']} fr, {rm[w]['blocks']} blocks)"]
        for k, lab in keys:
            v = rm[w]["v"][(k, "clean")]
            r.append(f"{v[0]:.3f} / {v[3]:.3f}")
        rows.append(r)
    tbl = table(["REAL, primary windows", "C", "R-GRT", "C+R-CFAR", "C+R-GRT", "MetaBEV"], rows, [26, 14.8, 14.8, 14.8, 14.8, 14.8], size=24)
    body = col(tbl, p("Each cell: Chamfer (m) / F@0.5. Fold-fifth checkpoints, clean-validation thresholds, no retraining. Day and night are different routes; dusk has 15 blocks (descriptive). CIs are in the report.", 24, MUT),
               warn("REAL data from our own red-rover captures; one night capture. The reference row is simulated-free fifth clean for scale only.", 24), gap=14)
    return slide("tab2", "Latest tables · Real-world day, dusk, night: Chamfer and F@0.5", body, n, N,
                 "docs/results/v4-realworld-report.md, “Window set: primary” (PR #23); fifth-clean reference from docs/v4-trackA-results.md.",
                 "Real-world table with both metrics. The day reference is hard for the radar; day C+R-CFAR is ahead of C+R-GRT on both metrics (only the Chamfer CI excludes 0).", tag="real", pad_top=170, gap=14)


# ===================================================================== Patterns
@reg("pat1", "s6")
def _(n, N):
    rows = [
        ["1", "GRT's gain over CFAR appears when the camera fails (night, smoke, snow, no camera), not in clean daylight", "Sim: all CIs exclude 0, night S4 −0.33, smoke S4 −1.55 m; clean −0.030 [−0.050, −0.009]. REAL night −0.58 [−0.70, −0.46]; REAL day CFAR ahead +0.20", "dev-fold + REAL (one night)", "a second night route where CFAR fusion is as good"],
        ["2", "GRT loses when the radar itself degrades (rain, mud)", "Rain +0.10 to +0.53, mud S3 to S4 +1.06 / +1.58; clutter alone +0.29 (rain S3)", "dev-fold, simulation-dependent (film ASSUMED)", "a real rain capture; a film-free ablation that reverses"],
        ["3", "Fusion with CFAR follows the failing camera", "REAL night φ 0.59 vs 0.18; sim φ for CFAR not computed", "REAL, descriptive", "sim φ for CFAR near GRT's; CFAR 1 sweep removes it"],
        ["4", "Fusion can be worse than radar alone when one sensor fails (C2)", "9 / 8 / 12 of 21 rows fail (fifth / central / ptbreeze), the same night S3 to S4, smoke S2 to S4, mud S3 to S4 on all; REAL night +0.13 [0.08, 0.19] m", "pre-registered (KILL), sim + REAL", "n/a: measured; open is a recipe that fixes it"],
        ["5", "A mud-blocked R-GRT is worse than an empty map", "Above 5.59 m on mud S3 to S4 (fifth, ptbreeze), S4 (central)", "dev-fold, control", "real blocked-radome capture (dropped); mud is simulated"],
        ["6", "The two metrics rarely disagree in a resolved way", "54 agree, 0 disagree of 69; 23 of 23 fold means; real 8 / 0 / 3 / 0 / 1", "descriptive", "a cell where both CIs exclude 0 with opposite signs"],
    ]
    tbl = table(["#", "Statement", "Evidence", "Strength", "Would falsify"], rows, [4, 22, 38, 17, 19], size=24)
    return slide("pat1", "Patterns → insights: six candidate statements and how strong each is", tbl, n, N,
                 "Evidence from tests 1 to 10 (slides " + no("t1a") + " to " + no("t11d") + "). An insight here is a development-fold finding unless pre-registered and confirmed.",
                 "Candidate statements to check, not to assert. Statements 1 and 4 have a pre-registered real-world check (one night). Statement 3 rests on one real capture. Statement 5 is simulated mud on three folds. No final folds.", tag="dev", pad_top=166)


@reg("pat2", "s6")
def _(n, N):
    w = NUM = json.loads((HERE / "figs/numbers.json").read_text())["whofails"]
    im, h = img("whofails", 980, "Scatter of C+R-GRT minus C+R-CFAR against camera-only error minus radar-only error for 63 fold-rows")
    right = col(
        card("DERIVED HERE · 這張圖在說什麼", f"Track A 表裡 {w['n']} 個 fold-row：camera 比 radar 越差，GRT 減 CFAR 就越往下掉，幾乎是一條直線（rank correlation {w['spearman']:.2f}）。Camera 較弱的 {w['camera_weaker'][0]} 個 row，GRT 領先 {w['camera_weaker'][1]} 個；radar 較弱或打平的 {w['radar_weaker_or_tie'][0]} 個 row，GRT 只領先 {w['radar_weaker_or_tie'][1]} 個。", PURPLE, 24),
        card("HYPOTHESIS · 我的猜測", "網路應該跟著比較好的那個 sensor 走；密的 GRT map 讓它做得到，稀疏的 CFAR 輸入就做不到。這是 insight 3 在模擬裡的樣子。", ORANGE, 24),
        warn("有點循環論證：x 軸裡有 R-GRT，也就是 GRT 自己的輸出，GRT fusion 只要跟著它的 radar 走，兩個軸就一起動。只是描述；這個相關係數是為這份 deck 算的，不在已 merge 的文件裡。", 24), width=680, gap=10)
    body = row(col(im, width=980), right, gap=36)
    return slide("pat2", "Insights · Who fails decides who wins", body, n, N,
                 "Derived from the per-fold Chamfer and paired tables of docs/v4-trackA-results.md (make_figs.py fig_whofails); not pre-registered.",
                 "Scatter of the paired difference against camera error minus radar error. To break the circularity we need radar-only CFAR Chamfer on the same rows (next analyses). The correlation is a derived number for this deck.", tag="derived")


@reg("pat3", "s6")
def _(n, N):
    cards = [
        card("SIMULATED WEATHER · 天氣是模擬的", "每個天氣 row 都是模擬（v3.2）。Night radar = clean（構造上就是）；rain film 是 ASSUMED；smoke 幾乎沒動 radar。真實 night 只有一次 capture。", ORANGE, 25),
        card("DEVELOPMENT FOLDS, ONE SEED · 只有三個 fold、一個 seed", "三個 fold、seed 0；唯一的 seed check 顯示 CFAR 換 seed 動的幅度跟 gap 差不多。Fold-mean CI 只涵蓋 fold 內的抽樣，不含 fold 之間的差異。Final fold 沒碰。", ORANGE, 25),
        card("ASYMMETRIES THAT FAVOUR CFAR · 對 CFAR 比較有利的地方", "CFAR 有 5 個 sweep，GRT 只有 1 個 frame；CFAR 還多了 power 和 Doppler channel。這些條件都對 GRT 不利，所以 GRT 贏的地方不是因為偏袒它。", TEAL, 25),
        card("WHAT IS NOT A CLAIM · 不能當 claim 的", "C1 和 C2 都 KILL 了。「camera 壞掉時 GRT 有幫助」是要再確認的發現，不是 claim；positioning 那頁偏好的 paper 框架是 analysis + protocol，不是「GRT 贏」。", INK, 25),
    ]
    body = col(row(cards[0], cards[1], gap=24, align="stretch"), row(cards[2], cards[3], gap=24, align="stretch"), gap=24)
    return slide("pat3", "Insights · What limits every statement", body, n, N,
                 f"{TA_SRC}, Disclosures; docs/experiments.md Protocol v4; positioning pages in main-handoff.md.",
                 "A reminder of limits. The positioning page recommends analysis plus protocol, with benchmark plus lessons as fallback; Po-Lin has not decided.", tag="dev")


# ===================================================================== Dig deeper
@reg("dig1", "s6")
def _(n, N):
    rows = [
        ["RA, 3 folds", "Is GRT's gain learning, or just a dense map?", "about 58 GPU-h (line 65)", "running, GPU 3"],
        ["CFAR 1 sweep, fifth", "Separates the sweep asymmetry from the representation", "about 11 GPU-h", "running"],
        ["Strata AP (B2) + R-CFAR head", "When is CFAR good enough? (Tables A to C)", "about 2 to 4 GPU-h", "waits det-v1 freeze, ~11/14"],
        ["R-tok head on frozen tokens", "Does the token beat occupancy at detection?", "at most 6 GPU-h (est. ~3.5)", "no result yet; waits the freeze"],
        ["Real-world RA / CFAR-1 add-on", "Does the real night result survive the controls?", "about 0.1 GPU-h each", "after their fifth runs"],
        ["Real-world qualitative detection", "Do radar-only boxes look sensible on real frames?", "0.14 GPU-h", "done, PR #28, #29 (slides " + no("t11b", "t11d") + ")"],
        ["C3 + Track B", "Is C+L+R most robust when LiDAR fails?", "about 200 GPU-h", "decision due by 11/23"],
        ["Final-fold confirmation", "Do dev-fold findings hold on held-out folds?", "+88 GPU-h", "decision due by 11/20"],
    ]
    tbl = table(["Already queued or decided", "Question it answers", "Cost (estimates)", "State"], rows, [24, 36, 20, 20], size=23)
    return slide("dig1", "How to dig deeper (1): what is already queued or decided", tbl, n, N,
                 "main-handoff.md (amend line, B2 wait, R-tok, decision queue); docs/designs/v4-amendment-strata.md. All GPU-h are estimates except where booked.",
                 "Queued items need no decision from Po-Lin now, except the two decisions at the bottom (C3 + Track B by 11/23 and final-fold confirmation by 11/20).", tag="pend", pad_top=170)


@reg("dig2", "s6")
def _(n, N):
    rows = [
        ["N1", "φ of C+R-CFAR on the 21 simulated rows (same control, one more column)", "Tests insight 3 in simulation, not only on real night", "CPU; Eng about half a day", "yes (my idea)"],
        ["N2", "Radar-only CFAR Chamfer on the same 21 rows", "Breaks the circularity in “who fails decides who wins”; gives C2 an independent radar baseline", "CPU if caches exist (to check)", "yes"],
        ["N3", "Paired differences split by ego speed (stored pose)", "Why ptbreeze effects are 3 to 10 times larger", "CPU", "yes"],
        ["N4", "Fusion vs R-GRT error by range on night S3, smoke S3", "Where C2 fails: far cells, camera depth smear?", "CPU, stored logits", "yes"],
        ["N5", "Selector signals as diagnostics: AUC per signal, then on REAL day and night maps", "每個訊號帶多少資訊；“dead map” 在真實資料上會不會誤觸發（不比誰挑得準）", "CPU", "yes (Po-Lin 11/11)"],
        ["N6", "Calibrate the R head threshold on fifth maps (it fires only at map about 0.79); later Doppler or multi-frame head input", "Is the head the bottleneck at 2 to 10 m? Threshold: CPU; retrain about 0.65 GPU-h per head (B2 rate)", "CPU, then small GPU", "yes (main's idea)"],
        ["N7", "Token probes on more attributes, plus a PCA picture of the frozen token (slide " + no("t7e") + ")", "解凍之前，token 裡已經有哪些 radar 屬性", "CPU, fifth cache exists", "yes (Po-Lin 11/11)"],
        ["N8", "Second night route; snow capture; person behind a car", "More than one night; independent GT for the radar claim", "Po-Lin's hours and weather", "his call"],
    ]
    tbl = table(["#", "New analysis", "What it would tell us", "Cost", "Needs"], rows, [5, 31, 32, 20, 12], size=23)
    return slide("dig2", "How to dig deeper (2): new ideas, cheapest first", tbl, n, N,
                 "Proposals from the analysis of tests 1 to 11 and from Po-Lin's comments of 11/11; none is approved or queued.",
                 "New ideas, ranked by cost. N1 to N7 are CPU only and use stored records, except N6 whose retrain is small GPU. Seed 1 on central and ptbreeze was dropped on Po-Lin's comment of 11/11. N8 is Po-Lin's calendar.", tag="pend", pad_top=170)


@reg("src", "s6")
def _(n, N):
    items = ["docs/v4-trackA-results.md (PR #16, #19, #25, #27)", "docs/v4-realworld-results.md; docs/results/v4-realworld-report.md and -f05-report.md (PR #20, #23, #24, #26, #27)",
             "docs/v4-amend-progress.md (PR #21, #22); docs/designs/v4-amendment-strata.md; docs/designs/v4-ra-freeze.md; docs/designs/v4-realworld.md",
             "docs/experiments.md Protocol v4 sections; docs/design-system.md; docs/figures/v4-realworld/",
             "Notion: rain normaliser 414503add8a681e29af4fca34c87fdd3; sensor selection 413503add8a6817d8a85e4d885974e68; radar representation 413503add8a681838e0ada7e85c3e3ff; rain at 77 GHz 412503add8a681c99abed0f07fdec25d",
             "data_s4/results/v4_amend/controls.md (not in a merged doc); main-handoff.md (read-only, for dates, costs and status)"]
    lis = "".join(f"<li>{i}</li>" for i in items)
    body = col(f'<ul style="font-size:27px;line-height:1.4;color:{INK}">{lis}</ul>',
               card("NOT SOURCED IN A MERGED DOC", "The correlation on slide " + no("pat2") + " is derived for this deck; the Explore numbers are from Notion pages; phi in simulation is from the data_s4 control output; ranges and GPU-h in “dig deeper” are estimates.", ORANGE, 26), gap=18)
    return slide("src", "Sources, and the numbers that are not in a merged doc", body, n, N,
                 "Figures: presentation/v4-catchup/make_figs.py; deck: build_deck.py (branch design/v4-catchup).",
                 "Source list. All numbers in tables come from the merged docs through docparse.py.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    (root / "project/slides").mkdir(parents=True, exist_ok=True)
    N = len(SL)
    for i, (sid, sec, fn) in enumerate(SL, 1):
        (root / f"project/slides/{sid}.html").write_text(fn(i, N))
    order = [s[0] for s in SL]
    starts = {}
    for sid, sec, _ in SL:
        starts.setdefault(sec, sid)
    sections = {k: {"description": SECTIONS[k][0], "start": starts[k]} for k in SECTIONS if k in starts}
    deck = {"v": 4, "createdOnFiles": {"v": 1, "at": "2026-11-11T22:00:00Z"}, "lists": "css", "title": "Protocol v4 Catch-up", "cover": "cover", "order": order,
            "sections": sections,
            "faces": {"fira-sans": {"family": "Fira Sans", "href": "https://fonts.googleapis.com/css2?family=Fira+Sans:wght@300;400;500;600&display=swap"}},
            "designSystems": [{"title": "Fusion Look", "namespace": "fusion-look", "artifact": "https://claude.ai/artifact/NJizaLxjXoEeDhqVUyy3eU",
                               "version": "1793907831-43a1", "copiedAt": "2026-11-11T22:00:00Z"}]}
    (root / "project/deck.json").write_text(json.dumps(deck))
    print(N, "slides;", ", ".join(f"{i}:{s[0]}" for i, s in enumerate(SL, 1)))


if __name__ == "__main__":
    main()
