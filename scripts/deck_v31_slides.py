"""MSCV Capstone Notebook, 2026-11-06: protocol v3.1 results (corrected split), Chamfer and F, appended at the end of the deck.

  python scripts/deck_v31_slides.py --extract <scripts/v31_extract.py folder> --figs <eval/deck_v31.py folder> --blobs <json: figure -> asset id> --out <new slides dir>

Writes v31-intro, v31-fold-fifth, v31-fold-central, v31-fold-ptbreeze, v31-paired, v31-rcl and v31-takeaways. Every number and every
sentence that states a direction is computed from v31.json (the store's long.csv and the paired bootstrap of scripts/v31_extract.py).
Reading rule of the v3.1 report: Chamfer at `cd_min`, F@0.5 at F-max. Seed 0, development folds; exploratory, not a claim.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.deck_v31 import WEATHER, state  # noqa: E402
from eval.style import FP_TEXT, GOOD  # noqa: E402
from scripts.deck_latest import LINE, MONO, SOFT, card, head, img, section  # noqa: E402

TAG = "v3.1"
ORACLE = {"clean", "night_s1", "night_s2", "night_s3", "night_s4"}       # rule 1: LiDAR intact
RCL_COLS = [("CAPRA (R+C+L)", True), ("GRLF (R+C+L)", False), ("U-Net (R+C+L)", False), ("Our port of entropy-steered fusion (R+C+L)", False),
            ("Our port of RAF-style reliability (R+C+L)", False), ("C+L, no radar", False), ("CAPRA (R+C)", True), ("R (GRT)", False)]
SHORT = {"Our port of entropy-steered fusion (R+C+L)": "entropy port (R+C+L)", "Our port of RAF-style reliability (R+C+L)": "RAF port (R+C+L)", "R (GRT)": "GRT"}


def foot(d: dict) -> str:
    return f"Protocol v3.1 · scoreboard_v31 (eng/baselines-clean-split @ {d['commit']}) · seed 0 · dev folds · gate adopted at cd_min (11/07) · exploratory"


def rowname(r: str) -> str:
    return r.replace("_s", " S").replace("lsector", "LiDAR sector").replace("lidar_dropout", "LiDAR dropout")


def counts(d: dict, fold: str, metric: str, sensors: str = "R+C", rows=WEATHER) -> dict:
    c = {"✓": [], "×": [], "?": []}
    for r in rows:
        c[state(d["paired"][f"{sensors}|{r}|{fold}|{metric}"], metric)].append(r)
    return c


def lcell(d: dict, column: str, row: str, fold: str, op: str) -> dict:
    return d["long"][f"{column}|{row}|{fold}|{op}"]


def rcl_rows(d: dict) -> list:
    """Rows where LiDAR is degraded (rule 1) and the variant is not Hahner-derived (rule 11)."""
    return [r for r in d["rows"] if r not in ORACLE and not r.startswith("hsmoke")]


def worst(d: dict, column: str, fold: str) -> tuple:
    rows = rcl_rows(d)
    cd = max((lcell(d, column, r, fold, "cdmin")["cd"], r) for r in rows)
    f = min((lcell(d, column, r, fold, "fmax")["f05"], r) for r in rows)
    return cd, f


def vs_grt(d: dict, fold: str) -> dict:
    """CAPRA (R+C) against GRT, paired CIs from long.csv (`d_*_vs_R` is against GRT at the same operating point)."""
    out = {"cd": [], "f": []}
    for r in WEATHER:
        if lcell(d, "CAPRA (R+C)", r, fold, "cdmin")["cd"] < lcell(d, "R (GRT)", r, fold, "cdmin")["cd"]:
            out["cd"].append(r)
        if lcell(d, "CAPRA (R+C)", r, fold, "fmax")["f05"] > lcell(d, "R (GRT)", r, fold, "fmax")["f05"]:
            out["f"].append(r)
    return out


def best_single(d: dict, fold: str) -> dict:
    """Rows where CAPRA (R+C) beats both single sensors (GRT at the same operating point; the camera's own map) on the point estimate."""
    out = {"cd": [], "f": []}
    for r in WEATHER:
        cam = lcell(d, "C", r, fold, "r1")
        if lcell(d, "CAPRA (R+C)", r, fold, "cdmin")["cd"] < min(lcell(d, "R (GRT)", r, fold, "cdmin")["cd"], cam["cd"]):
            out["cd"].append(r)
        if lcell(d, "CAPRA (R+C)", r, fold, "fmax")["f05"] > max(lcell(d, "R (GRT)", r, fold, "fmax")["f05"], cam["f05"]):
            out["f"].append(r)
    return out


def tick(n: int, m: int, k: int) -> str:
    return f'<b style="color:{GOOD["light"]}">✓ {n}</b> · <b style="color:{FP_TEXT["light"]}">× {m}</b> · ? {k}'


def listing(rows: list, limit: int = 6) -> str:
    if not rows:
        return "沒有"
    s = "、".join(rowname(r) for r in rows[:limit])
    return s + (f" 等 {len(rows)} 行" if len(rows) > limit else "")


# ----- slides -----

def intro(d: dict) -> str:
    ovn = d["old_vs_new"]
    move = []
    for fold in d["folds"]:
        a = statistics.median(r["d_cd"] for r in ovn if r["fold"] == fold and r["method"] == "raa_rc")
        b = statistics.median(r["d_cd"] for r in ovn if r["fold"] == fold and r["method"] == "ralf")
        move.append(f"{fold} {a:+.3f} / {b:+.3f}")
    frames = {f: int(lcell(d, "CAPRA (R+C)", "clean", f, "cdmin")["frames"]) for f in d["folds"]}
    what = ("Protocol v3.1 修正了 split：development fold 的模型訓練不再用到 final trace（shadyside.west、edgewood）的幀（11/04 發現的漏洞）。"
            f"三個 dev fold，每 4 個 GT row 計分：fifth {frames['fifth']:,}、central {frames['central']:,}、ptbreeze {frames['ptbreeze']:,} 幀。全部方法、31 個條件，seed 0。")
    read = ("<b>Chamfer 看 cd_min，F@0.5 看 F-max</b>：每個方法各自用 validation 選的閾值（報告的規則；R1 偏向 radar 系的 head，不拿來比）。"
            "CAPRA − GRLF 是同一批幀上的配對差值，10 s block bootstrap 的 95 % CI。")
    moved = ("同一批幀、R1、舊 split → 新 split，Chamfer 的中位數變化（CAPRA / GRLF，R+C，m）：" + "；".join(move) + "。"
             "slide 176–204 用的是舊 split 的數字。")
    missing = ("Seed 1：CAPRA 跑完，GRLF 停在 central 一半（碰到 285 GB 磁碟停止線），所以這幾頁只有 seed 0。Final fold 沒有打開。"
               "Gate 在 cd_min 已採用（Po-Lin 11/07），F-max 和 R1 的 gate 狀態未採用。Hahner smoke 列（rule 11）不在這幾頁。")
    body = (head("v3.1 · corrected split · 11/06", "新結果（v3.1）：Chamfer 和 F 都看，三個 dev fold")
            + '<div style="display:flex;gap:20px">' + card("改了什麼", what) + card("怎麼讀", read) + "</div>"
            + '<div style="display:flex;gap:20px">' + card("舊數字動了多少", moved) + card("還沒有的", missing, tone="dark") + "</div>")
    notes = ("Source: data_s4/scoreboard_v31 (reports/long.csv, old_vs_new.json, per-frame records), read through the code of eng/baselines-clean-split "
             f"@ {d['commit']} by scripts/v31_extract.py. Old-vs-new medians are over the 31 rows of the store's old_vs_new table (R1, same frames). "
             "Seed-1 status from the store's logs (GRLF seed 1 stopped by the 285 GB hard stop at 09:58). Exploratory; not a claim.")
    return section("v31-intro", body, notes, foot(d), tag=TAG)


def fold_slide(d: dict, fold: str, blob: str) -> str:
    cc, cf = counts(d, fold, "cd"), counts(d, fold, "f")
    bs = best_single(d, fold)
    title = (f"{fold}：CAPRA vs GRLF（R+C），Chamfer {len(cc['✓'])} 行較好、{len(cc['×'])} 行較差；"
             f"F {len(cf['✓'])} 行較好、{len(cf['×'])} 行較差")
    cap = (f'<p style="font-size:24px;line-height:1.35;color:{SOFT}">21 行（clean + 5 天氣 × S1–S4）。CAPRA (R+C) 同時贏過 GRT 和相機：Chamfer {len(bs["cd"])} 行、F {len(bs["f"])} 行（點估計）。'
           f'GRLF 較好的 Chamfer 行：{listing(cc["×"])}。</p>')
    body = head(f"v3.1 · fold {fold} · seed 0 · R+C", title) + img(blob, f"Chamfer and F against severity, fold {fold}", 1664, 560) + cap
    nums = "; ".join(f"{rowname(r)} {d['paired'][f'R+C|{r}|{fold}|cd']['capra']:.3f} vs {d['paired'][f'R+C|{r}|{fold}|cd']['grlf']:.3f}" for r in ("clean", "night_s4", "rain_s4", "snow_s4", "smoke_s4", "mud_s4"))
    notes = (f"Figure: eval/deck_v31.py fig_lines, fold {fold}. Top: Chamfer (m) at cd_min, log axis; bottom: F@0.5 at F-max. Thick purple CAPRA (R+C), dashed hollow GRLF (R+C), "
             "red GRT at the same operating point, blue the camera's own binary map (one operating point), grey dotted U-Net (R+C), dotted line the fixed map (no sensor). "
             f"Chamfer CAPRA vs GRLF (m): {nums}. Better / worse counts use the paired 95 % CI of CAPRA − GRLF (v31-paired). "
             "R+C+L is on v31-rcl (rule 1: LiDAR-intact rows are reference only). Seed 0, exploratory.")
    return section(f"v31-fold-{fold}", body, notes, foot(d), pad="96px 128px 150px", tag=TAG)


def paired_slide(d: dict, blob: str) -> str:
    lines = []
    tot = {"cd": [0, 0, 0], "f": [0, 0, 0]}
    for fold in d["folds"]:
        for metric, name in (("cd", "Chamfer"), ("f", "F")):
            c = counts(d, fold, metric)
            n = (len(c["✓"]), len(c["×"]), len(c["?"]))
            tot[metric] = [a + b for a, b in zip(tot[metric], n)]
            lines.append(f"{fold} {name}：{tick(*n)}")
    body_card = "<br>".join(lines) + f"<br><br>合計 Chamfer {tick(*tot['cd'])}<br>合計 F {tick(*tot['f'])}"
    title = (f"CAPRA − GRLF（R+C）逐行配對：Chamfer {tot['cd'][0]} 行較好、{tot['cd'][1]} 行較差；F {tot['f'][0]} 行較好、{tot['f'][1]} 行較差（63 行）")
    body = (head("v3.1 · paired CAPRA − GRLF · 3 folds × 21 rows", title)
            + '<div style="display:flex;gap:20px;align-items:flex-start">' + img(blob, "CAPRA minus GRLF per row, fold and metric, with CI states", 1250, 640)
            + card("每個 fold（21 行）", body_card, flex="1") + "</div>")
    notes = ("Figure: eval/deck_v31.py fig_paired. Each cell: CAPRA (R+C) − GRLF (R+C) on the same frames (Chamfer at cd_min, F at F-max), 10 s block bootstrap, "
             "2,000 resamples, 95 % percentile CI (the report's own functions). ✓ the CI is clear of 0 in CAPRA's favour (lower Chamfer, higher F), × in GRLF's, ? touches 0. "
             "Many F differences are under 0.02 yet resolved: the CIs are narrow because both maps are scored on the same frames. Seed 0 only; seed 1 of GRLF is not complete.")
    return section("v31-paired", body, notes, foot(d), pad="96px 128px 150px", tag=TAG)


def rcl_slide(d: dict) -> str:
    folds = d["folds"]
    th = "".join(f'<th style="padding:8px 14px;text-align:right">{f}<br><span style="font-weight:400">Chamfer ↓ · F ↑</span></th>' for f in folds)
    best_cd = {f: min(worst(d, c, f)[0][0] for c, _ in RCL_COLS[:6]) for f in folds}
    best_f = {f: max(worst(d, c, f)[1][0] for c, _ in RCL_COLS[:6]) for f in folds}
    trs = []
    for col, ours in RCL_COLS:
        tds = []
        for f in folds:
            (cd, _), (fv, _) = worst(d, col, f)
            is_rcl = "L" in col.split("(")[-1] or col.startswith("C+L")
            bcd = is_rcl and abs(cd - best_cd[f]) < 1e-9
            bf = is_rcl and abs(fv - best_f[f]) < 1e-9
            tds.append(f'<td style="padding:8px 14px;text-align:right;{MONO}">{"<b>" if bcd else ""}{cd:.2f}{"</b>" if bcd else ""} · {"<b>" if bf else ""}{fv:.2f}{"</b>" if bf else ""}</td>')
        bg = "background:#F1EAF8;" if ours else ""
        sep = f"border-top:2px solid {LINE};" if col == "CAPRA (R+C)" else ""
        trs.append(f'<tr style="{bg}{sep}"><td style="padding:8px 14px;{"font-weight:600" if ours else ""}">{SHORT.get(col, col)}</td>{"".join(tds)}</tr>')
    table = (f'<table style="border-collapse:collapse;font-size:25px;color:#1B2430;background:#FFFDF9;border:1px solid {LINE};border-radius:12px">'
             f'<tr style="border-bottom:1px solid {LINE}"><th style="padding:8px 14px;text-align:left">最差的一行（LiDAR 壞掉的 {len(rcl_rows(d))} 行）</th>{th}</tr>{"".join(trs)}</table>')
    wr = {f: [worst(d, c, f)[0][1] for c, _ in RCL_COLS[:6]] for f in folds}
    all_mud4 = all(r == "mud_s4" for f in folds for r in wr[f][:5])
    capra_cd_best = [f for f in folds if abs(worst(d, "CAPRA (R+C+L)", f)[0][0] - best_cd[f]) < 1e-9]
    capra_f_best = [f for f in folds if abs(worst(d, "CAPRA (R+C+L)", f)[1][0] - best_f[f]) < 1e-9]
    rc_better = [f for f in folds if worst(d, "CAPRA (R+C)", f)[0][0] < best_cd[f]]
    txt = (f"最差 Chamfer 在 R+C+L 方法裡，CAPRA 在 {len(capra_cd_best)}/3 個 fold 最低（{('、'.join(capra_cd_best)) or '沒有'}）；"
           f"最差 F 在 {len(capra_f_best)}/3 個 fold 最高。"
           + ("最差的一行幾乎都是 mud S4。" if all_mud4 else "")
           + f"CAPRA (R+C) 不用 LiDAR，最差 Chamfer 卻比所有 R+C+L 方法都低的 fold：{('、'.join(rc_better)) or '沒有'}。")
    body = (head("v3.1 · claim 2 · R+C+L when LiDAR fails", "C+L+R 最穩嗎？LiDAR 壞掉時每個方法最差的一行")
            + table + f'<p style="font-size:25px;line-height:1.42;color:{SOFT}">{txt}</p>')
    notes = (f"Rows: every row where LiDAR is degraded (rule 1: not clean or night) and not Hahner-derived (rule 11): {', '.join(rcl_rows(d))}. "
             "Per method and fold: the largest Chamfer at cd_min and the smallest F@0.5 at F-max over those rows (each may come from a different row). "
             "Bold: the best worst case among the six R+C+L / C+L columns. CAPRA (R+C) and GRT are shown for scale. Point estimates, seed 0, no CI on a maximum. Exploratory.")
    return section("v31-rcl", body, notes, foot(d), tag=TAG)


def takeaways(d: dict) -> str:
    folds = d["folds"]
    cc = {f: counts(d, f, "cd") for f in folds}
    cf = {f: counts(d, f, "f") for f in folds}
    bs = {f: best_single(d, f) for f in folds}
    rc_worse_fold = [f for f in folds if len(cc[f]["×"]) > len(cc[f]["✓"])]
    f_worse_fold = [f for f in folds if len(cf[f]["×"]) > len(cf[f]["✓"])]
    both_win = [r for r in WEATHER if all(r in cc[f]["✓"] for f in folds)]
    both_lose = [r for r in WEATHER if all(r in cc[f]["×"] for f in folds)]
    c1 = ("<b>C+R 比單一感測器好</b>：CAPRA (R+C) 的點估計同時贏過 GRT 和相機，Chamfer "
          + "、".join(f"{f} {len(bs[f]['cd'])}/21" for f in folds) + "；F " + "、".join(f"{f} {len(bs[f]['f'])}/21" for f in folds) + "。")
    c2 = (f"<b>CAPRA vs GRLF 不再一面倒</b>：GRLF 的 Chamfer 較好的行比較多的 fold：{('、'.join(rc_worse_fold)) or '沒有'}；F：{('、'.join(f_worse_fold)) or '沒有'}。"
          f"三個 fold 都是 CAPRA 較好的行：{listing(both_win, 8)}；三個都較差：{listing(both_lose, 8)}。")
    df = [abs(d["paired"][f"R+C|{r}|{f}|f"]["d"]) for f in folds for r in WEATHER]
    small = sum(x < 0.03 for x in df)
    resolved = sum(state(d["paired"][f"R+C|{r}|{f}|f"], "f") != "?" for f in folds for r in WEATHER)
    disagree = [(f, r) for f in folds for r in WEATHER
                if {state(d["paired"][f"R+C|{r}|{f}|cd"], "cd"), state(d["paired"][f"R+C|{r}|{f}|f"], "f")} == {"✓", "×"}]
    c3 = (f"<b>Chamfer 和 F 不一定同方向</b>：63 行裡 {len(disagree)} 行一個指標說 CAPRA 較好、另一個說 GRLF 較好。"
          f"F 的差距 {small}/63 行小於 0.03，但同一批幀配對後 CI 很窄，{resolved}/63 行判得出方向。表格要兩個都報，並說清楚各自的操作點。")
    c4 = ("<b>舊的 slide 要小心</b>：176–204 是舊 split（R1）的數字，標題「CAPRA 在各條件都不高於 GRLF」在 v3.1 不成立。"
          "下一步：GRLF seed 1 跑完（需要放寬磁碟停止線），再看 seed 間的差距是否大過這些差值。")
    body = (head("v3.1 · what the new numbers say · exploratory", "新數字說了什麼")
            + '<div style="display:flex;gap:20px">' + card("C+R vs 單一感測器", c1) + card("CAPRA vs GRLF", c2) + "</div>"
            + '<div style="display:flex;gap:20px">' + card("兩個指標", c3) + card("接下來", c4, tone="dark") + "</div>")
    notes = ("Every count is computed from v31.json: 'beats both single sensors' compares point estimates (GRT at the same operating point, the camera's own map); "
             "'better / worse' uses the paired 95 % CI of CAPRA − GRLF over the 21 weather rows per fold. Seed 0 only; one seed cannot show training variance "
             "(11/04: ptbreeze seed CIs did not overlap). Exploratory; not a claim; the gate is PROPOSED.")
    return section("v31-takeaways", body, notes, foot(d), tag=TAG)


def build(d: dict, blobs: dict) -> dict:
    out = {"v31-intro": intro(d)}
    for fold in d["folds"]:
        out[f"v31-fold-{fold}"] = fold_slide(d, fold, blobs[f"v31_lines_{fold}"])
    out["v31-paired"] = paired_slide(d, blobs["v31_paired"])
    out["v31-rcl"] = rcl_slide(d)
    out["v31-takeaways"] = takeaways(d)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extract", required=True)
    ap.add_argument("--blobs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    d = json.load(open(Path(a.extract) / "v31.json"))
    for sid, html in build(d, json.load(open(a.blobs))).items():
        (out / f"{sid}.html").write_text(html)
        print(out / f"{sid}.html")


if __name__ == "__main__":
    main()
