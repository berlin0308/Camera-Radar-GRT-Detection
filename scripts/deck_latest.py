"""MSCV Capstone Notebook, 2026-11-06: a version line on every slide and the "latest progress" slides.

  python scripts/deck_latest.py --slides <restyled slides dir> --out <new slides dir> --figures <folder with numbers.json> \\
      --blobs lines=<id> modes=<id> gate=<id>

Version line (bottom of the slide): `OLD · as of <date> · protocol <v> · commit <hash>` on a slide that reports results, decisions, plans or
proposals dated before the current protocol; `background · as of <date> · commit <hash>` on a definition or explainer. The commit is the first
commit on master that contains that state (the history is listed in COMMITS). Result slides from 10/15 on also say that development-fold
training used final-trace frames (found 11/04, Notion home page and data_s4/scoreboard/STATUS.md).
New slides: every number is read from the scoreboard gate table or from numbers.json written by eval/deck_figures.py, or taken from the
sources named in each slide's notes. Visible text of the old slides is not touched: only one line is added before the speaker notes.
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.style import FP_TEXT, GOOD, MUTED, SENSORS  # noqa: E402
from scoreboard.defs import ROOT  # noqa: E402

# first master commit that contains the state of that date (git log --format='%h %ad' master)
COMMITS = [("09/24", "bac1b1a"), ("09/25", "23c0ae0"), ("09/27", "7f91db9"), ("09/30", "ac407d9"), ("10/06", "2e49ea7"), ("10/13", "b4f218b"), ("10/15", "4732587"), ("10/16", "85acfd6"), ("11/03", "e52c60a"), ("11/04", "706f852")]
LEAK_FROM = (10, 15)   # T2 / GRLF protocol runs: development-fold training used final-trace frames (STATUS.md 11/04)
TODAY = "2026-11-06"


def md(s: str) -> tuple:
    m, d = s.split("/")
    return int(m), int(d)


def commit_for(date: str) -> str:
    for last, h in COMMITS:
        if md(date) <= md(last):
            return h
    return COMMITS[-1][1]


def protocol_for(date: str) -> str:
    d = md(date)
    if d < (10, 17):
        return "none (before v1)"
    if d == (10, 17):
        return "v1 (superseded)"
    return "v3 (v3.1 clean split pending)"


# -- which slides are old and as of when (decided from each slide's eyebrow, section and notes; see docs/design-system.md) ----------
SECTION_DATE = {"intro": "10/18", "context": "10/18", "bench": "10/02", "lab": "10/10", "lit": "10/08", "plan": "10/12", "matt": "10/12", "reframe": "10/13",
                "learn-doppler": "10/13", "learn-speed": "10/14", "status-1014": "10/14", "learn-grt-decoder": "10/14", "learn-gate1": "10/15",
                "learn-detection": "10/15", "learn-t2": "10/16", "learn-t2-extend": "10/16", "learn-t2-lidar": "10/16", "deliver": "10/18",
                "for-matt-t2": "10/18", "results": "10/18", "next": "10/18"}
SLIDE_DATE = {"status": "10/12", "r-table0": "09/24", "r-sector": "09/25", "r-threshold": "10/02", "r-sweep": "10/02", "r-weights": "10/02", "r-avail": "10/05",
              "r-g1": "10/06", "r-claimrows": "10/07", "r-p11": "10/08", "r-b1": "10/10", "r-hahner": "10/08", "r-grade": "10/08", "r-stage0": "10/09",
              "r-scoreboard": "10/10", "r-physgate": "10/10", "r-deadzone": "10/11", "r-decision": "10/11", "r-table5": "10/08", "res-rules": "10/16",
              "res-protocol": "10/17", "res-g1r": "10/17", "res-lidar": "10/16", "cosmos": "10/01", "dt-status": "10/02", "pipeline": "10/09"}
OLD_SECTIONS = {"lab", "plan", "matt", "reframe", "status-1014", "learn-gate1", "learn-speed", "for-matt-t2", "results", "next"}
OLD_SLIDES = {"status", "dt-status", "t2-result", "t2-threshold", "t2-thr-diag", "t2-thr-assume", "t2-thr-det"}
RESULT_SECTIONS = {"lab", "status-1014", "learn-gate1", "learn-speed", "for-matt-t2", "results", "next"}
RESULT_SLIDES = {"t2-result", "t2-threshold", "t2-thr-diag", "t2-thr-assume", "t2-thr-det"}


def section_of(deck: dict) -> dict:
    out, cur = {}, None
    start = {v["start"]: k for k, v in deck["sections"].items()}
    for i in deck["order"]:
        cur = start.get(i, cur)
        out[i] = cur
    return out


def tag_text(slide: str, section: str) -> tuple:
    date = SLIDE_DATE.get(slide) or SECTION_DATE[section]
    short = date.lstrip("0")
    old = slide in OLD_SLIDES or section in OLD_SECTIONS
    if not old:
        return False, f"background · as of {short} · commit {commit_for(date)}"
    t = f"OLD · as of {short} · protocol {protocol_for(date)} · commit {commit_for(date)}"
    if (section in RESULT_SECTIONS or slide in RESULT_SLIDES) and md(date) >= LEAK_FROM:
        t += " · dev-fold training used final-trace frames (found 11/04)"
    return True, t


CURRENT = ("latest-", "ex-", "det-", "v31-")    # id prefixes of the current slides (this script, scripts/deck_examples.py, deck_detsem_slides.py, deck_detv1_slide.py, deck_v31_slides.py)
TAG_RE = re.compile(r"<p style=\"position:absolute;left:128px;bottom:6px;[^>]*>[^<]*</p>\n")


def add_tag(html: str, text: str, old: bool, dark: bool) -> str:
    """Add (or replace) the version line. Running twice on the same slide leaves one line."""
    html = TAG_RE.sub("", html)
    colour = ("#FF8A3D" if dark else FP_TEXT["light"]) if old else ("#9AA6B4" if dark else MUTED["light"])
    p = (f'<p style="position:absolute;left:128px;bottom:6px;width:1664px;font-family:\'IBM Plex Mono\',\'Courier New\',monospace;font-size:24px;'
         f'font-weight:{700 if old else 400};color:{colour}">{text}</p>\n')
    return html.replace("<aside>", p + "<aside>", 1) if "<aside>" in html else html.replace("</section>", p + "</section>", 1)


# -- the new slides -----------------------------------------------------------------------------------------------------------------
F = "font-family:'IBM Plex Sans','Noto Sans TC',Arial,sans-serif"
MONO = "font-family:'IBM Plex Mono','Courier New',monospace"
BG, INK_, CARD, LINE, SOFT = "#F6F4EF", "#1B2430", "#FFFDF9", "#E2DED5", "#4A5563"


def section(sid: str, body: str, notes: str, foot: str, pad: str = "104px 128px 150px", tag: str = "latest") -> str:
    return (f'<section id="{sid}" data-transition="fade" style="background:{BG};color:{INK_};{F};padding:{pad};display:flex;flex-direction:column;gap:22px">\n{body}\n'
            f'<p style="position:absolute;left:128px;bottom:44px;width:1664px;{MONO};font-size:24px;color:#6B7280">{foot}</p>\n'
            f'<p style="position:absolute;left:128px;bottom:6px;width:1664px;{MONO};font-size:24px;color:{MUTED["light"]}">{tag} · as of {TODAY[5:].replace("-", "/").lstrip("0")}</p>\n'
            f'<aside>{notes}</aside>\n</section>\n')


def head(eyebrow: str, title: str) -> str:
    return (f'<div style="display:flex;flex-direction:column;gap:8px"><p style="{MONO};font-size:24px;letter-spacing:2px;text-transform:uppercase;color:{MUTED["light"]}">{eyebrow}</p>'
            f'<h2 style="font-size:48px;font-weight:600;line-height:1.15">{title}</h2></div>')


def card(title: str, body: str, flex: str = "1", tone: str = "light") -> str:
    bg, fg, sub = (CARD, INK_, SOFT) if tone == "light" else (INK_, "#F6F4EF", "#C9D2DC")
    border = f"border:1px solid {LINE};" if tone == "light" else ""
    return (f'<div style="flex:{flex};display:flex;flex-direction:column;gap:10px;background:{bg};{border}padding:24px 28px;border-radius:16px">'
            f'<h3 style="font-size:30px;font-weight:600;color:{fg}">{title}</h3><p style="font-size:25px;line-height:1.42;color:{sub}">{body}</p></div>')


def img(blob: str, alt: str, w: int, h: int) -> str:
    return f'<img src="/_blob/{blob}" alt="{alt}" style="width:{w}px;height:{h}px;object-fit:contain;background:#FFFFFF;border:1px solid {LINE};border-radius:12px">'


def gate_counts() -> tuple:
    g = json.load(open(ROOT / "reports/gate_tier2_r1.json"))
    fus = {("ralf", "CR"), ("raa_rc", "CR"), ("ralf", "CLR"), ("raa_rcl", "CLR")}
    c, bad = {}, set()
    for k, v in g.items():
        f, s, m, mo, r = k.split("|")
        if (m, mo) in fus:
            c[v["state"]] = c.get(v["state"], 0) + 1
            if v["state"] in ("below", "unresolved"):
                bad.add(r)
    return c, sorted(bad)


def chip(color: str, name: str, sub: str) -> str:
    return (f'<div style="display:flex;align-items:center;gap:12px;width:300px"><div style="width:44px;height:44px;border-radius:8px;background:{color};flex:none"></div>'
            f'<div style="display:flex;flex-direction:column;gap:0"><p style="font-size:26px;font-weight:600;line-height:1.2">{name}</p><p style="{MONO};font-size:24px;color:{SOFT};line-height:1.2">{sub}</p></div></div>')


def stripes_svg(colors: list, label: str, uid: str) -> str:
    n = len(colors)
    polys = "".join(f'<polygon points="{x},0 {x + 14},0 {x + 14 - 56},56 {x - 56},56" fill="{colors[(x // 14) % n]}"/>' for x in range(0, 140, 14))
    return f'<svg viewBox="0 0 84 56" width="150" height="100" aria-label="{label}" xmlns="http://www.w3.org/2000/svg"><clipPath id="{uid}"><rect width="84" height="56" rx="6"/></clipPath><g clip-path="url(#{uid})">{polys}</g></svg>'


def new_slides(fig_numbers: dict, blobs: dict) -> dict:
    c, bad = gate_counts()
    names = {"mud_s3": "mud S3", "mud_s4": "mud S4", "rain_s4": "rain S4", "hsmoke_s3": "Hahner S3 †", "hsmoke_s4": "Hahner S4 †"}
    exceptions = ", ".join(names[r] for r in bad)
    n = fig_numbers["latest_lines"]["numbers"]
    for cond in ("night", "rain", "snow", "smoke", "mud"):      # the title says CAPRA (R+C) is not higher than GRLF (R+C): refuse to build if the data disagree
        assert all(a <= b for a, b in zip(n[f"{cond}/CAPRA (R+C)"], n[f"{cond}/GRLF (R+C)"])), cond
    out = {}

    out["latest-status"] = section(
        "latest-status",
        head("Latest · 11/06 · where the project stands", "記分牌做完了，也發現一個要重跑的問題；設計系統已套到兩份 deck")
        + f'<div style="display:flex;gap:20px">{card("記分牌 (PR #7, 11/04)", f"data_s4/scoreboard/ 一份存檔，所有方法在同一套 metric 下。Gate 仍是 PROPOSED，所有結果是探索性的。11.14 GPU-h，321 GB。R1 的 fusion 欄位：{c['pass']} pass · {c['below']} below · {c['unresolved']} unresolved · {c['reference']} reference。")}'
        + card("發現的問題 (11/04)", "開發 fold 的模型用了 shadyside.west 和 edgewood 共 4,177 幀訓練，和 protocol v3 第 1 條不符。記分牌的 validation 幀已排除它們（1,113 / 1,057 / 874）。處理：Eng package eng/baselines-clean-split（protocol v3.1，100 GPU-h、300 GB 預算，Po-Lin 11/05 決定），舊結果保留並標明。") + '</div>'
        + f'<div style="display:flex;gap:20px">{card("Research / Explore (11/04，探索性)", "CAPRA 的增益從哪來、什麼限制了 detection；先修記分牌再談 fusion objective；記分牌 Tier 1 改變了什麼；camera features 進 CAPRA：事先訂的門檻沒過（一個 fold、一個 seed）。")}'
        + card("設計系統 (PR #8, #9)", "一組顏色在亮、暗底都能用；GT 黑（暗底白）、雷達紅、mix 用斜紋。Notebook 和 How Fusion Fails 已換色；舊 slide 在底部標版本、commit、protocol。", tone="dark") + '</div>'
        + f'<div style="background:{CARD};border:1px solid {LINE};border-radius:16px;padding:18px 28px;display:flex;flex-direction:column;gap:6px">'
        f'<p style="font-size:25px;line-height:1.4"><b>怎麼讀每張 slide 底部那一行：</b><span style="color:{FP_TEXT["light"]}"><b>OLD</b></span> · as of 日期 · protocol 版本 · commit = 結果、決定、計畫或提案，日期早於目前的協定；<b>background</b> = 定義或說明，不隨結果變。commit 是 master 上第一個包含當時狀態的 commit。</p>'
        f'<p style="font-size:25px;line-height:1.4;color:{SOFT}">接下來：11/20 progress oral + 所有真實拍攝完成 · 11/23 Tables 1–3 + 5 · 12/7 final。</p></div>',
        "Sources: docs/experiments.md 'Scoreboard results (2026-11-04)' (counts verified against data_s4/scoreboard/reports/gate_tier2_r1.json: 744 fusion cells, 646 / 32 / 6 / 60); data_s4/scoreboard/STATUS.md section 5 (final traces in dev-fold training, validation frames 1,113 / 1,057 / 874); docs/designs/baselines-clean-split.md on branch eng/baselines-clean-split (v3.1, budget, decision 2026-11-05; the package was still running when this slide was made, so nothing in it is a result yet); the Notion home page callout and its 11/04 Research and Explore entries (titles only). Milestones from CLAUDE.md. The version line on each old slide: first master commit that contains that state, so 10/17 and 10/18 slides point at e52c60a, which was committed on 11/03.",
        "MSCV Capstone Notebook · latest · status")

    out["latest-gate"] = section(
        "latest-gate",
        head("Latest · scoreboard Tier 2 · PROPOSED gate, exploratory", f"31 行裡 {31 - len(bad)} 行站得住；問題集中在 mud 和 Hahner")
        + img(blobs["gate"], "Gate table: 31 rows by 7 columns for three folds. Almost all cells pass; mud S3 and mud S4 are mostly below the fixed map.", 1664, 470)
        + f'<div style="display:flex;gap:20px">{card("數字 (R1，seed 0 + 1)", f"fusion 四欄 × 3 fold × 2 seed × 31 行 = 744 格：{c['pass']} pass，{c['below']} below，{c['unresolved']} unresolved，{c['reference']} reference。每一格 fusion 都過的行：{31 - len(bad)} / 31。例外：{exceptions}。")}'
        + card("怎麼讀", "pass = Chamfer 和 F 都明顯贏過「不看傳感器的固定地圖」。reference = LiDAR 沒壞的行，L 與 R+C+L 只當參考（rule 1）。† = Hahner 模擬器（CC BY-NC，只做研究，不進 Oshkosh 交付物）。") + '</div>',
        "Figure: eval/deck_figures.py (fig_t1gate), from data_s4/scoreboard/reports/gate_tier2_r1.json (cell colours from seed 0, a dot where seed 1 differs); the same figure is on How Fusion Fails 't1gate'. Counts and the five exception rows verified from the JSON on 11/06. The gate is PROPOSED, not adopted (Po-Lin decides); every number is exploratory; development folds only. Hahner rows: rule 11.",
        "MSCV Capstone Notebook · latest · scoreboard")

    def pair(cond: str, name_a: str, name_b: str, i: int) -> str:
        return f"{n[f'{cond}/{name_a}'][i]:.3f} vs {n[f'{cond}/{name_b}'][i]:.3f}"
    out["latest-lines"] = section(
        "latest-lines",
        head("Latest · CAPRA vs GRLF, per condition and severity · fifth, seed 0", "R+C：CAPRA 在各個條件都不高於 GRLF；R+C+L 只看 LiDAR 真的壞掉的行")
        + img(blobs["lines"], "Chamfer against severity for night, rain, snow, smoke and mud: GRT, camera, GRLF and CAPRA with R+C, and R+C+L only for smoke S3 to S4 and mud.", 1664, 416)
        + f'<div style="display:flex;gap:20px">{card("數字（m，CAPRA vs GRLF，R+C）", f"rain S4 {pair('rain', 'CAPRA (R+C)', 'GRLF (R+C)', 4)}；snow S4 {pair('snow', 'CAPRA (R+C)', 'GRLF (R+C)', 4)}；mud S3 {pair('mud', 'CAPRA (R+C)', 'GRLF (R+C)', 3)}；night S4 {pair('night', 'CAPRA (R+C)', 'GRLF (R+C)', 4)}。")}'
        + card("R+C+L 的規則", f"clean、night、rain、snow 和 smoke S1–S2 的 LiDAR 沒壞，R+C+L 等於抄 GT 的傳感器（GRLF 低到 0.02–0.10 m），所以不畫。只畫 smoke S3–S4 和 mud：smoke S4 CAPRA {n['smoke/CAPRA (R+C+L)'][4]:.3f} vs GRLF {n['smoke/GRLF (R+C+L)'][4]:.3f}；mud S3 {pair('mud', 'CAPRA (R+C+L)', 'GRLF (R+C+L)', 3)}。fifth smoke S3 反而是 GRLF 較低（{n['smoke/GRLF (R+C+L)'][3]:.3f} vs {n['smoke/CAPRA (R+C+L)'][3]:.3f}）。") + '</div>',
        "Figure: eval/deck_figures.py (fig_latest_lines); every value is read from data_s4/scoreboard/reports/gate_tier2_r1.json (fifth, seed 0, R1, every 2nd GT row, Chamfer in m). Thick purple = CAPRA (ours), thin dashed = GRLF; red = GRT radar, blue = camera, dotted = the fixed map (1.792 m on fifth). 'CAPRA is not higher than GRLF' holds for R+C on every plotted point on fifth; it is one fold and one seed, exploratory, and not a claim. R+C+L is shown only where LiDAR fails (rule 1): on the other rows GRLF (R+C+L) sits at 0.02-0.10 m because it copies the sensor the ground truth comes from. This slide says nothing about the other two folds: see the gate table.",
        "MSCV Capstone Notebook · latest · CAPRA vs GRLF")

    out["latest-maps"] = section(
        "latest-maps",
        head("Latest · how to read a BEV map now", "兩種圖，不混在同一格：看哪裡錯，或看哪個傳感器看到")
        + img(blobs["modes"], "Camera frame, the error map of GRLF R+C at low light S3, and the same cells drawn as R+C stripes.", 1664, 458)
        + f'<div style="display:flex;gap:20px">{card("Error mode（看哪裡錯）", f"只有三種顏色：灰青 = 預測且 0.5 m 內有真值，橘 = 預測但附近沒有真值（false positive），黑 = LiDAR 真值（GT）。這一幀 GRLF 的 CD {fig_numbers['modes']['numbers']['GRLF R+C']['cd']:.2f} m：左邊那塊橘色是暗處的 camera 假格子。")}'
        + card("Source mode（看誰看到）", "同一批格子按傳感器上色：雷達紅、camera 藍、LiDAR 青綠。R+C、R+C+L 這種混合全部畫成斜紋，不再畫紫色或酒紅；每條斜紋是一個傳感器。") + '</div>',
        "Figure: eval/deck_figures.py (fig_modes): fifth row 2956, low light S3, GRLF R+C stored logits at R1 (seed 0). The camera panel is the clean frame: low light is simulated and not applied to this photo. Error mode and source mode are never mixed in one panel (docs/design-system.md). Stripes: Po-Lin asked for stripes and no purple on 2026-11-06; eval/style.py bev_colours, period chosen for slide size (14 px).",
        "MSCV Capstone Notebook · latest · maps")

    out["latest-palette"] = section(
        "latest-palette",
        head("Latest · design system (Fusion Look)", "顏色代表傳感器；形狀、粗細和線型代表方法；橘色只代表錯")
        + f'<div style="display:flex;gap:30px;align-items:flex-start"><div style="display:flex;flex-direction:column;gap:12px">'
        f'<div style="display:flex;gap:10px">{chip(SENSORS["R"], "radar", SENSORS["R"] + " · 圓")}{chip(SENSORS["C"], "camera", SENSORS["C"] + " · 方")}{chip(SENSORS["L"], "LiDAR", SENSORS["L"] + " · 三角")}</div>'
        f'<div style="display:flex;gap:10px">{chip(SENSORS["R+C"], "R+C", SENSORS["R+C"] + " · 菱形")}{chip(SENSORS["C+L"], "C+L", SENSORS["C+L"])}{chip(SENSORS["R+C+L"], "R+C+L", SENSORS["R+C+L"] + " · 十字")}</div>'
        f'<div style="display:flex;gap:10px">{chip("#111111", "GT", "黑；暗底翻成白")}{chip("#E8590C", "錯誤", "FP · 附 × 或文字")}{chip(GOOD["light"], "pass", "附 ✓")}</div></div>'
        f'<div style="display:flex;flex-direction:column;gap:6px;align-items:center"><div style="display:flex;gap:14px">{stripes_svg([SENSORS["R"], SENSORS["C"]], "R+C stripes", "s2")}{stripes_svg([SENSORS["R"], SENSORS["C"], SENSORS["L"]], "R+C+L stripes", "s3")}</div>'
        f'<p style="font-size:24px;color:{SOFT}">R+C · R+C+L 的配方條紋</p></div></div>'
        + f'<div style="display:flex;gap:20px">{card("方法怎麼分", "同樣的傳感器用同一個色相：CAPRA 粗實線、實心標記；GRLF 細虛線、空心標記；沒有傳感器的基線（固定地圖、U-Net…）灰色點線，並直接標名字。")}'
        + card("檢查過什麼", "dataviz 驗證器，六個傳感器色兩兩比較：標記對底 ≥ 3:1（亮 3.11、暗 3.01）；正常視力最近一對 ΔE 15.1；紅色盲 9.7、綠色盲 8.9。沒試過真實投影仪，也沒請色盲讀者看，只有模擬。") + '</div>',
        "Source: docs/design-system.md and eval/style.py (tests/test_style.py pins every hex and re-checks the distances). Choices that are Po-Lin's (2026-11-05 and 11-06): GT black, radar red, option C 'warm means radar', one palette for light and dark, stripes for mixed BEV regions, full rollout. Defaults I took and he has not confirmed: R+C+L wine, stripes in legends and bars, no braided line. Marker shapes: radar circle, camera square, LiDAR triangle, R+C diamond, R+C+L plus. The old orange accent in this deck is now a neutral slate, because orange means error.",
        "MSCV Capstone Notebook · latest · design system")

    out["latest-next"] = section(
        "latest-next",
        head("Latest · what is open", "待決定與下一步（來源都在 notes）")
        + f'<div style="display:flex;gap:20px">{card("等 Po-Lin 決定", "Gate（記分牌的 pass 標準）要不要採用：目前是 PROPOSED。final-trace 問題怎麼處理：v3.1 重跑已經在做，結果出來後，舊結果的角色。")}'
        + card("Eng 在做", "eng/baselines-clean-split：protocol v3.1（clean split），所有方法在同樣的切分下重訓、重測；不改任何 claim。完成前，舊 slide 的結果都標 OLD。") + '</div>'
        + f'<div style="display:flex;gap:20px">{card("這份 deck", "舊 slide 已在底部標版本；76 張 Notebook 圖和大部分 How Fusion Fails 的圖還是舊配色，因為資料不在記分牌存檔、或腳本不在 repo。要不要補一個 --out 選項把它們也重畫，是下一步。")}'
        + card("時程", "11/20 progress oral + 所有真實拍攝完成 · 11/23 Tables 1–3 + 5（Table 4 看真實拍攝）· 12/7 final · 2027-01-15 paper stop-loss。", tone="dark") + '</div>',
        "Sources: CLAUDE.md (milestones, rule list); docs/designs/baselines-clean-split.md on eng/baselines-clean-split (status: Eng lane, decision of 2026-11-05, package budget 100 GPU-h and 300 GB; the design says nothing here changes a claim and the claim gate stays PROPOSED); data_s4/scoreboard/STATUS.md; docs/design-system.md ('Figures kept'). The Notion home page 'Milestones' list was last updated 10/12 for the first items and says 11/7 and 11/14 for Gate 1 and Gate 2; CLAUDE.md dates the progress oral 11/20 and Tables 1-3 + 5 11/23: where they differ this slide follows CLAUDE.md.",
        "MSCV Capstone Notebook · latest · open")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slides", required=True, help="restyled slides folder (scripts/deck_restyle.py output)")
    ap.add_argument("--deck-json", required=True, help="the deck's current deck.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figures", required=True, help="folder with numbers.json from eval/deck_figures.py")
    ap.add_argument("--blobs", nargs=3, required=True, metavar=("lines=ID", "modes=ID", "gate=ID"))
    a = ap.parse_args()
    deck = json.load(open(a.deck_json))
    sec = section_of(deck)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    old = other = 0
    for f in sorted(Path(a.slides).glob("*.html")):
        html = f.read_text()
        if sec.get(f.stem) is None or f.stem.startswith(CURRENT):      # a slide this script or deck_examples.py added: no version line, it is current
            (out / f.name).write_text(html)
            continue
        isold, text = tag_text(f.stem, sec[f.stem])
        dark = bool(re.search(r"<section[^>]*background:#1B2430", html))
        (out / f.name).write_text(add_tag(html, text, isold, dark))
        old += isold
        other += not isold
    blobs = dict(b.split("=") for b in a.blobs)
    made = new_slides(json.load(open(Path(a.figures) / "numbers.json")), blobs)
    for sid, html in made.items():
        (out / f"{sid}.html").write_text(html)
    print(f"{old} slides tagged OLD, {other} tagged background, {len(made)} new slides")


if __name__ == "__main__":
    main()
