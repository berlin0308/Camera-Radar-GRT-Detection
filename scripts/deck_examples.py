"""MSCV Capstone Notebook, 2026-11-06: example slides, one weather x severity row per slide (night, rain, snow, smoke, mud x S1-S4).

  python scripts/deck_examples.py --figures <folder with numbers.json and ex_*.png from eval/deck_figures.py --only examples> \\
      --blobs <json: {"ex_night_s1": "<asset id>", ...}> --out <new slides dir>

Writes ex-intro, ex-<cond>-s<level> (20), ex-summary and ex-takeaways. Every number is read from numbers.json (frame choice, per-frame shares, the
example frame's scores), from data_s4/scoreboard/reports/gate_tier2_r1.json (fifth, seed 0, R1 means; states of all folds and seeds)
or from configs/degradation.yaml (degradation parameters). Nothing here is a claim: one fold, one seed, the PROPOSED gate, exploratory.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402

from eval.style import FP_TEXT, GOOD  # noqa: E402
from scoreboard.defs import ROOT  # noqa: E402
from scripts.deck_latest import CARD, LINE, MONO, SOFT, card, head, img, section  # noqa: E402

CONDS = ("night", "rain", "snow", "smoke", "mud")
ZH = {"night": "低光", "rain": "雨", "snow": "雪", "smoke": "煙", "mud": "泥（罩面遮蓋）"}
FOLDS, SEEDS = ("fifth", "central", "ptbreeze"), (0, 1)
SCOREBOARD = "scoreboard 11/04 (706f852) · protocol v3, v3.1 clean split pending · dev-fold training used final-trace frames (found 11/04)"
TAG = "examples"


def gate() -> dict:
    return json.load(open(ROOT / "reports/gate_tier2_r1.json"))


def mean(g: dict, key: str, row: str, fold: str = "fifth", seed: int = 0) -> dict:
    return g[f"{fold}|{seed}|{key}|{row}"]


def states(g: dict, key: str, row: str) -> list:
    return [g[f"{f}|{s}|{key}|{row}"]["state"] for f in FOLDS for s in SEEDS if f"{f}|{s}|{key}|{row}" in g]


def weather(cfg: dict, cond: str, level: int) -> tuple:
    """(camera, radar) parameter text of one row, read from configs/degradation.yaml."""
    i = level - 1
    c, r = cfg["camera"][cond], cfg["radar"].get(cond)
    cam = {"night": lambda: f"曝光 ×1/{round(1 / c['exposure'][i])} + 感光雜訊",
           "rain": lambda: f"{c['rate_mm_h'][i]} mm/h，雨絲 + 鏡頭水滴 {c['lens_drops'][i]} 顆",
           "snow": lambda: f"{c['rate_mm_h'][i]} mm/h，消光 {c['beta_per_km'][i]} /km",
           "smoke": lambda: f"能見度 {c['visibility_m'][i]} m",
           "mud": lambda: f"鏡頭被遮 {c['coverage'][i]:.0%}"}[cond]()
    if r is None:
        rad = "不變"
    elif cond == "smoke":
        rad = f"{r['gamma_db_km'][i]} dB/km（22 m 內幾乎無感）"
    else:
        rad = f"罩面 {r['cover_two_way_db'][i]} dB（雙程）、相位誤差 {r['phase_error_deg'][i]}°"
    return cam, rad


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def example_slide(cond: str, level: int, ex: dict, g: dict, cfg: dict, blob: str) -> str:
    row = f"{cond}_s{level}"
    st = ex["rows"][row]
    m = ex["maps"][row]
    cap, grlf, grt, cam = (mean(g, k, row) for k in ("raa_rc|CR", "ralf|CR", "R|R", "C|C"))
    grt0, cam0 = mean(g, "R|R", "clean"), mean(g, "C|C", "clean")
    fixed = cap["cd_fixed"]
    cam_txt, rad_txt = weather(cfg, cond, level)
    best_name, best = min((("GRT", grt["cd"]), ("camera", cam["cd"])), key=lambda t: t[1])
    s6 = states(g, "raa_rc|CR", row)
    n_pass = s6.count("pass")
    f_cap, f_grlf = m["CAPRA R+C (ours)"], m["GRLF R+C"]

    effect = (f"camera：{cam_txt}<br>雷達：{rad_txt}<br>"
              f"GRT {grt0['cd']:.2f} → <b>{grt['cd']:.2f}</b> m · camera {cam0['cd']:.2f} → <b>{cam['cd']:.2f}</b> m（clean → 這一級）")
    rel = (grlf["cd"] - cap["cd"]) / grlf["cd"]
    vs_best = (f"比最好的單一（{best_name} {best:.2f}）低 {pct((best - cap['cd']) / best)}" if cap["cd"] < best
               else f"<span style=\"color:{FP_TEXT['light']}\">沒有低於 {best_name} 單獨（{best:.2f}）</span>")
    frame_wins = f_cap["cd"] < f_grlf["cd"]
    frame_txt = (f"這一幀 CAPRA {f_cap['cd']:.2f} vs GRLF {f_grlf['cd']:.2f} m（{'' if frame_wins else '輸，'}第 {st['frame_pct']:.0f} 百分位）；"
                 f"CAPRA 的格子 GRT 也有 {pct(f_cap['in_grt'])}、camera 也有 {pct(f_cap['in_cam'])}")
    wins = [f"比 GRLF 低 {pct(rel)}（{grlf['cd']:.2f} → <b>{cap['cd']:.2f}</b> m），{pct(st['share_better_grlf'])} 的幀贏 GRLF", vs_best]
    gaps = []
    if frame_wins:
        wins.append(frame_txt)
    else:
        gaps.append(f"<span style=\"color:{FP_TEXT['light']}\">{frame_txt}</span>")
    if n_pass < len(s6):
        gaps.append(f"<span style=\"color:{FP_TEXT['light']}\"><b>Gate {n_pass}/{len(s6)} pass</b>（固定地圖 {fixed:.2f} m）</span>")
    gaps.append(f"輸給 GRT 單獨的幀 {pct(1 - st['share_better_grt'])}，輸給 camera 單獨 {pct(1 - st['share_better_c'])}")
    gaps.append(f"這一幀 FP {pct(1 - f_cap['p'])}（0.5 m 內沒有 GT），漏掉 GT {pct(1 - f_cap['r'])}")

    title = f"{ZH[cond]} S{level}：CAPRA {cap['cd']:.2f} m · GRLF {grlf['cd']:.2f} · GRT {grt['cd']:.2f} · camera {cam['cd']:.2f}"
    body = (head(f"Example · {cond} S{level} · fifth row {ex['frame']} · seed 0 · R1", title)
            + '<div style="display:flex;gap:22px;align-items:flex-start">'
            + img(blob, f"{cond} S{level} on fifth row {ex['frame']}: simulated camera input, LiDAR ground truth, and source-mode maps of GRT radar, the camera model, GRLF R+C and CAPRA R+C: fusion cells coloured by the single sensors that also predict them.", 960, 514)
            + '<div style="flex:1;display:flex;flex-direction:column;gap:14px">'
            + small_card("天氣做了什麼", effect)
            + small_card("CAPRA 好在哪", "<br>".join(wins))
            + small_card("可以加強", "<br>".join(gaps))
            + '</div></div>')
    notes = (f"Figure: eval/deck_figures.py (fig_examples), file ex_{cond}_s{level}.png. Frame: fifth GT row {ex['frame']} ({ex['gt_cells']} GT cells), the same frame for S1-S4 of {cond}; "
             f"rule fixed before looking at any map: {ex['rule']}; this frame's mean gain over S1-S4 = {ex['gain_mean_s1_s4']:.3f} m, it sits at percentile {st['frame_pct']:.0f} of the gain for this row. "
             f"Camera panel: the stored pinhole frame (data_s4/cache/camera_frames/pinhole) through augment/camera_physics.py Degrader({cond}, {level}), the input of the trained camera model. "
             f"Maps: GRT and camera from the stored caches, GRLF and CAPRA from stored logits at R1 (seed 0); source mode (Po-Lin 11/06): GRT red, camera blue, a fusion cell red if GRT also predicts it, blue if the camera model does, R+C stripes if both, grey if neither; GT black on top. "
             f"Fold means and states: data_s4/scoreboard/reports/gate_tier2_r1.json (fifth, seed 0; states over 3 folds x 2 seeds: {', '.join(s6)}). "
             f"Frame shares: per-frame records (scoreboard.load.records), {st['frames']} frames (every 2nd GT row). Degradation parameters: configs/degradation.yaml. "
             f"One fold, one seed, the PROPOSED gate: exploratory, not a claim. LiDAR plays no part in R+C, so rule 1 does not apply here.")
    return section(f"ex-{cond}-s{level}", body, notes, SCOREBOARD, tag=TAG)


def small_card(title: str, body: str) -> str:
    return (f'<div style="display:flex;flex-direction:column;gap:4px;background:{CARD};border:1px solid {LINE};padding:12px 20px;border-radius:14px">'
            f'<h3 style="font-size:26px;font-weight:600">{title}</h3><p style="font-size:24px;line-height:1.3;color:{SOFT}">{body}</p></div>')


def intro_slide(numbers: dict) -> str:
    frames = " · ".join(f"{c} {numbers[c]['frame']}" for c in CONDS)
    body = (head("Examples · weather × severity · fifth, seed 0, R1", "20 個例子：每種天氣用同一幀，從 S1 看到 S4")
            + f'<div style="display:flex;gap:20px">{card("怎麼挑的（看圖之前就定好）", f"每一幀算 GRLF − CAPRA 的 Chamfer（R+C），四個等級取平均；只留 GT 格數 ≥ 中位數的幀；取第 80 百分位那一幀。所以是 CAPRA 常見的「贏一點」，不是最好的一幀。同一種天氣 S1–S4 都用同一幀，只換天氣強度。幀（fifth GT row）：{frames}。")}'
            + card("怎麼讀（source mode）", "左上是 camera 模型真正吃到的畫面（模擬天氣）。GRT 紅、camera 模型藍。GRLF 和 CAPRA 每一格按「哪個單一傳感器也預測了它」上色：紅 = GRT 也有，藍 = camera 也有，紅藍斜紋 = 兩個都有，灰 = 兩個都沒有。黑 = LiDAR GT。標題印這一幀的 Chamfer（m）、F@0.5 和格數；粗體 = CAPRA（我們的）。") + '</div>'
            + f'<div style="display:flex;gap:20px">{card("右邊三張卡", "天氣做了什麼：configs/degradation.yaml 的參數，和單一傳感器從 clean 到這一級的 fifth 平均 Chamfer。CAPRA 好在哪：整條 fifth 的平均與幀數比例，再加這一幀。可以加強：gate 狀態（3 fold × 2 seed）、輸給單一傳感器的幀數比例、這一幀的 FP 與漏掉的 GT。")}'
            + card("注意", "一個 fold、一個 seed、gate 還是 PROPOSED：探索性，不是 claim。開發 fold 的模型訓練時用到 final-trace 幀（11/04 發現，v3.1 重跑中）。R+C 不用 LiDAR，所以 rule 1 不影響這些例子。", tone="dark") + '</div>')
    notes = ("Sources: eval/deck_figures.py (pick_example, fig_examples) and scripts/deck_examples.py. The selection rule was written into the code before any example map was drawn; "
             "frame statistics come from the scoreboard's per-frame records (R1, seed 0, every 2nd GT row of outdoor/fifth). The camera panels use the same physics degrader as the trained camera model's inputs.")
    return section("ex-intro", body, notes, SCOREBOARD, tag=TAG)


def signed_pct(x: float) -> str:
    return f"−{pct(x)}" if x >= 0 else f"+{pct(-x)}"


def summary_slide(numbers: dict, g: dict) -> str:
    th = "".join(f'<th style="text-align:{a};padding:4px 12px;font-weight:600">{h}</th>' for h, a in
                 (("row", "left"), ("GRT", "right"), ("camera", "right"), ("GRLF", "right"), ("CAPRA", "right"), ("vs GRLF", "right"), ("幀贏 GRLF", "right"), ("幀贏兩個單一", "right"), ("gate", "left")))
    trs = []
    for c in CONDS:
        for lv in (1, 2, 3, 4):
            row = f"{c}_s{lv}"
            cap, grlf, grt, cam = (mean(g, k, row) for k in ("raa_rc|CR", "ralf|CR", "R|R", "C|C"))
            st = numbers[c]["rows"][row]
            s6 = states(g, "raa_rc|CR", row)
            n = s6.count("pass")
            gate_txt = f'<span style="color:{GOOD["light"] if n == len(s6) else FP_TEXT["light"]}">{"✓" if n == len(s6) else "×"} {n}/{len(s6)}</span>'
            best = min(grt["cd"], cam["cd"])
            capc = f'<b>{cap["cd"]:.2f}</b>' if cap["cd"] < best else f'<span style="color:{FP_TEXT["light"]}">{cap["cd"]:.2f}</span>'
            cells = (f"{c} S{lv}", f"{grt['cd']:.2f}", f"{cam['cd']:.2f}", f"{grlf['cd']:.2f}", capc, signed_pct((grlf["cd"] - cap["cd"]) / grlf["cd"]),
                     pct(st["share_better_grlf"]), pct(st["share_better_both"]), gate_txt)
            bg = f"background:{CARD};" if lv % 2 else ""
            trs.append("<tr style=\"" + bg + "\">" + "".join(f'<td style="text-align:{"left" if j in (0, 8) else "right"};padding:1px 12px">{v}</td>' for j, v in enumerate(cells)) + "</tr>")
    table = f'<table style="border-collapse:collapse;font-size:24px;line-height:1.22;{MONO}"><thead><tr style="border-bottom:2px solid {LINE}">{th}</tr></thead><tbody>{"".join(trs)}</tbody></table>'
    body = (head("Examples · summary · fifth, seed 0, R1 (Chamfer m)", "全部 20 行：CAPRA 粗體 = 低於兩個單一傳感器")
            + '<div style="display:flex;gap:26px;align-items:flex-start">' + table
            + '<div style="flex:1;display:flex;flex-direction:column;gap:14px">'
            + small_card("怎麼讀", "前四欄：fifth 平均 Chamfer（m，越低越好）。vs GRLF：CAPRA 比 GRLF 低多少。幀贏 GRLF、幀贏兩個單一：逐幀比較，CAPRA 較低的幀數比例。gate：CAPRA R+C 在 3 fold × 2 seed 裡 pass（兩個 metric 都明顯贏固定地圖）的格數。")
            + '</div></div>')
    notes = ("Every value: data_s4/scoreboard/reports/gate_tier2_r1.json (means: fifth, seed 0, R1; gate states over 3 folds x 2 seeds) and the per-frame shares in "
             "numbers.json from eval/deck_figures.py (fig_examples), 5,454 frames per row (every 2nd GT row). Exploratory: one fold and one seed for the means; the gate is PROPOSED.")
    return section("ex-summary", body, notes, SCOREBOARD, pad="96px 128px 150px", tag=TAG)


def takeaways_slide(numbers: dict, g: dict) -> str:
    """Findings, each computed from the summary table's numbers (no hand-written result)."""
    rows = [f"{c}_s{lv}" for c in CONDS for lv in (1, 2, 3, 4)]
    cd = {r: {k: mean(g, k, r)["cd"] for k in ("raa_rc|CR", "ralf|CR", "R|R", "C|C")} for r in ["clean"] + rows}
    st = {r: numbers[r.split("_")[0]]["rows"][r] for r in rows}
    rel = {r: (cd[r]["ralf|CR"] - cd[r]["raa_rc|CR"]) / cd[r]["ralf|CR"] for r in rows}
    name = lambda r: r.replace("_s", " S")
    join = lambda rs: "、".join(map(name, rs)) or "沒有"
    below_grlf = sum(rel[r] > 0 for r in rows)
    top = sorted(rows, key=lambda r: -rel[r])[:3]
    effect = "<br>".join(f"{c}：GRT {cd['clean']['R|R']:.2f} → {cd[f'{c}_s4']['R|R']:.2f}，camera {cd['clean']['C|C']:.2f} → {cd[f'{c}_s4']['C|C']:.2f}" for c in CONDS)
    radar_only = [r for r in rows if abs(cd[r]["R|R"] - cd[r]["raa_rc|CR"]) / cd[r]["R|R"] < 0.05]
    lose_grt = sorted(rows, key=lambda r: st[r]["share_better_grt"])[:3]
    failing = [r for r in rows if states(g, "raa_rc|CR", r).count("pass") < len(states(g, "raa_rc|CR", r))]
    not_best = [r for r in rows if cd[r]["raa_rc|CR"] >= min(cd[r]["R|R"], cd[r]["C|C"])]
    fp = "、".join(f"{name(r)} {pct(1 - numbers[r.split('_')[0]]['maps'][r]['CAPRA R+C (ours)']['p'])}" for r in failing)
    gate_title = f"{join(failing)} 還過不了 gate" if failing else "每一行都過 gate"
    failing_txt = "、".join(f"{name(r)}（GRT {cd[r]['R|R']:.2f}、camera {cd[r]['C|C']:.2f} m）" for r in failing) or "沒有"
    body = (head("Examples · what the 20 rows say · fifth, seed 0, R1", f"CAPRA 在 {below_grlf}/20 行低於 GRLF；{gate_title}")
            + f'<div style="display:flex;gap:20px">{card("CAPRA 好在哪", f"{below_grlf}/20 行 fifth 平均 Chamfer 低於 GRLF。贏最多：{"、".join(f"{name(r)}（−{pct(rel[r])}）" for r in top)}。{"每一行都低於最好的單一傳感器" if not not_best else "沒有低於最好的單一傳感器：" + join(not_best)}。")}'
            + card("各天氣對單一傳感器（clean → S4，m）", effect) + '</div>'
            + f'<div style="display:flex;gap:20px">{card("camera 幫不上的地方", f"CAPRA 和 GRT 相差不到 5%：{join(radar_only)}：camera 壞了，CAPRA 基本上就是雷達的結果。最常輸給 GRT 單獨的行：{"、".join(f"{name(r)}（{pct(1 - st[r]["share_better_grt"])} 的幀）" for r in lose_grt)}。")}'
            + card("要加強", f"gate 不是 6/6 pass：{failing_txt}，兩個單一傳感器都遠比 clean（GRT {cd['clean']['R|R']:.2f}、camera {cd['clean']['C|C']:.2f} m）差。這些行的例子幀，CAPRA 的格子 FP 比例：{fp or '—'}。下一步（建議）：讓 CAPRA 在兩個傳感器都不可信時少畫。", tone="dark") + '</div>')
    notes = ("Every number on this slide is computed by scripts/deck_examples.py (takeaways_slide) from data_s4/scoreboard/reports/gate_tier2_r1.json (fifth, seed 0, R1 means; gate states over 3 folds x 2 seeds) "
             "and numbers.json from eval/deck_figures.py (per-frame shares over 5,454 frames per row; the example frames' precision). The only words not computed: "
             "'draw less when neither sensor can be trusted', a suggestion, not a result. Exploratory: one fold, one seed; the gate is PROPOSED.")
    return section("ex-takeaways", body, notes, SCOREBOARD, tag=TAG)


def build(numbers: dict, blobs: dict, g: dict, cfg: dict) -> dict:
    out = {"ex-intro": intro_slide(numbers)}
    for c in CONDS:
        for lv in (1, 2, 3, 4):
            out[f"ex-{c}-s{lv}"] = example_slide(c, lv, numbers[c], g, cfg, blobs[f"ex_{c}_s{lv}"])
    out["ex-summary"] = summary_slide(numbers, g)
    out["ex-takeaways"] = takeaways_slide(numbers, g)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--figures", required=True)
    ap.add_argument("--blobs", required=True, help="JSON file: figure name (ex_<cond>_s<level>) -> asset id")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    numbers = json.load(open(Path(a.figures) / "numbers.json"))["examples"]["numbers"]
    made = build(numbers, json.load(open(a.blobs)), gate(), yaml.safe_load(open(REPO / "configs/degradation.yaml")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for sid, html in made.items():
        p = out / f"{sid}.html"
        if p.exists():
            raise FileExistsError(f"{p} exists: pass a new --out folder")
        p.write_text(html)
    print(f"{len(made)} slides: {', '.join(made)}")


if __name__ == "__main__":
    main()
