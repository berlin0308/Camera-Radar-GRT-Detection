"""MSCV Capstone Notebook, 2026-11-06: EXPLORATORY slides on the camera-semantics detection pilot (branch explore/detection-semantics).

  python scripts/deck_detsem_slides.py --extract <scripts/detsem_extract.py folder> --blobs <json: figure name -> asset id> --out <new slides dir>

Writes det-question, det-ex-gain, det-ex-miss, det-ex-copy, det-ex-wrong, det-numbers and det-meaning. Every number is read from
detsem.json, which scripts/detsem_extract.py took from the pilot's committed result files and stored boxes. The descriptions of what a
camera crop shows ("a group of people", "a pole with a crossing sign") are my reading of the crops, said as such in the notes.
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.style import FP_TEXT  # noqa: E402
from scripts.deck_examples import small_card  # noqa: E402
from scripts.deck_latest import card, head, img, section  # noqa: E402

TAG = "exploratory"
# frames whose camera crops I looked at (2026-11-06); a description is printed only for the frame it was written for
LOOKED_AT = {"gain": ("outdoor/fifth", 10892), "miss": ("outdoor/fifth", 10872), "copy": ("bike/ptbreeze.back", 2060), "wrong": ("outdoor/shadyside.central", 1980)}


def foot(d: dict) -> str:
    return f"EXPLORATORY · explore/detection-semantics @ {d['explore_commit']} · fold fifth, adapter seed 0 · camera-based teacher · Claude raters only"


def r2(x: float) -> str:
    return f"{x:.2f}"


def pc(x: float) -> str:
    return f"{x * 100:.0f}%"


def ci(d: dict) -> str:
    return f"+{d['point']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def question(d: dict) -> str:
    n = d["numbers"]
    g0 = n["stage0_G"]["stored"]
    body = (head("Explore · camera semantics into detection · exploratory", "detection head 只看得到一張佔據機率圖：相機的語意進得去嗎？")
            + f'<div style="display:flex;gap:20px">{card("問題", f"每個 detection head 只讀 CAPRA 的 BEV 佔據機率圖加位置，所以「這是人還是柱子」只能從圖的形狀猜。Stage 0：把錯的候選換成正確類別（naming oracle），行人 0–10 m 的 AP（chance 校正後）增加 G = {g0["G"]:.3f} [{g0["G_ci"][0]:.3f}, {g0["G_ci"][1]:.3f}]，所以「叫錯名字」確實是限制之一。")}'
            + card("Teacher（偽 GT）", "OpenBox：Grounding DINO + SAM2 從相機畫面找物體，再投到 LiDAR 上變 3D 框。它本身用相機，所以 AP 是「跟 teacher 一致」的 AP，不是人工標註。可見高度 h &lt; 0.5 m 的行人框不計分（ignore 規則）。") + '</div>'
            + '<div style="display:flex;gap:20px">'
            + card("四個 head（其他都一樣）", "<b>H0</b>：只有佔據圖（基準）。<br><b>H1</b>：+ camnet 最後一層 dec[0] 的特徵（凍結）。<br><b>H2</b>：+ camnet 壓掉高度之前的 FPN 特徵，每個方位角一條「射線」（凍結）。<br><b>H3</b>：H2，但 camnet 上層跟著 detection loss 一起訓練。")
            + card("結果", f"Stage 0 PASS · Stage 1 PASS（H1、H2）· Stage 2 {n['stage2_verdict']}（H3 學到 teacher 的錯）。v3.1 地圖（沒用 final-trace 幀）重做 Stage 0、1：結論一樣、幅度一樣。", tone="dark") + '</div>')
    notes = ("Sources: docs/designs/detection-semantics.md on branch explore/detection-semantics (Question, Stage 0-2, Results) and its committed verdict files, "
             f"read through scripts/detsem_extract.py (commit {d['explore_commit']}). G is Stage 0's gate on the stored map (verdict-s0.json). Exploratory: outside Protocol v3 item 11, not Table 5.")
    return section("det-question", body, notes, foot(d), tag=TAG)


def example(d: dict, name: str, blob: str) -> str:
    e = d["examples"][name]
    t = e["target"]
    rng = math.hypot(t["x"], t["y"])

    def seen(which: str, text: str) -> str:
        return text if (d["examples"][which]["trace"], d["examples"][which]["row"]) == LOOKED_AT[which] and (which != "miss" or LOOKED_AT["gain"] == (d["examples"]["gain"]["trace"], d["examples"]["gain"]["row"])) else ""
    rules = {"gain": "test 上 h ≥ 1 m、0–10 m、有計分的 teacher 行人框，H2 的 top-K 在 1 m 內有、H0 沒有",
             "miss": "同一類框，H0、H2 的 top-K 都沒有",
             "copy": "teacher 手評樣本（H-T）裡評為 not 的框，H3 的 top-K 有、H2 沒有",
             "wrong": "H-1 樣本裡 H2 多找到（gained）、但評為 not 的框"}[name]
    title = {"gain": "H2 找到、H0 沒找到的行人（test，fifth）", "miss": "H0 和 H2 都沒找到（test，fifth）",
             "copy": "H3 在 teacher 已知的錯誤上也出框（validation）", "wrong": "H2 多找到、但不是人的框（validation）"}[name]
    see = {"gain": lambda: f"距離 {rng:.1f} m，可見高度 {t['h']:.2f} m 的 teacher 行人框。H2（紫菱形）在框上有候選，H0 沒有。{seen('gain', '相機裡是一群站在郵筒旁的人。')}",
           "miss": lambda: f"距離 {rng:.1f} m、高 {t['h']:.2f} m 的 teacher 行人框。1 m 內兩個 head 都沒有候選。{seen('miss', '相機裡是站在垃圾桶旁的幾個人，跟上一張是同一個路口。')}",
           "copy": lambda: f"teacher 的行人框（可見高度 {t['stratum'][0]['h']:.2f} m，H-T 分層 {t['stratum'][0]['stratum']}{'，在 ignore 規則下不計分' if t['stratum'][0]['stratum'] == 'short' else ''}），Claude 評為 not。{seen('copy', '相機裡是電線杆和行人穿越標誌。')}H3（紫空心方塊）在這裡出框，H0、H2 沒有。",
           "wrong": lambda: f"距離 {rng:.1f} m。H2 多找到的框，Claude 評為 not。{seen('wrong', '相機裡是停車場入口，沒有人。')}{d['numbers']['person_share']['h2_gained']['n']} 個評過的 H2 多找到的框裡，這種有 {e['pool']} 個。"}[name]()
    kw = d["numbers"]["known_wrong_recall"]
    means = {"gain": lambda: f"同類框在 test 上有 {e['pool']} 個（這張是 seed 0 抽一個）。H2 多找到的框 {pc(d['numbers']['person_share']['h2_gained']['p'])} 是人（Claude 評，n = {d['numbers']['person_share']['h2_gained']['n']}），跟 H0 自己找到的 {pc(d['numbers']['person_share']['h0_matched']['p'])} 差不多：不像是在抄 teacher。",
             "miss": lambda: f"同類框有 {e['pool']} 個。相機看得到人，佔據圖這裡卻沒有夠強的候選：除了「叫錯名字」，「沒找到」也限制 detection（Stage 0：預算內經 chance 校正的候選 recall 只有 {d['numbers']['stage0_G']['stored']['recall_budget']['corrected']:.2f}）。",
             "copy": lambda: f"33 個評為 not 的 teacher 框裡，H0 / H2 / H3 的 top-K 各打中 {kw['h0x_s0']['not']['recall']:.2f} / {kw['h2x_s0']['not']['recall']:.2f} / {kw['h3x_s0']['not']['recall']:.2f}。H3 打中而 H2 沒打中的有 {e['pool']} 個，這張是其中之一。" + ("這個框不計分，所以 AP 看不到這種錯：要靠手評。" if t["stratum"][0]["stratum"] == "short" else "AP 把這種框算成對的：要靠手評才看得到。"),
             "wrong": lambda: f"H2 的錯不是零，但很少（多找到的框 {pc(d['numbers']['person_share']['h2_gained']['p'])} 是人）。這種近距離、沒有人的框是之後要看的例子。"}[name]()
    body = (head(f"Explore · example · {e['trace']} row {e['row']} · exploratory", title)
            + '<div style="display:flex;gap:22px;align-items:flex-start">'
            + img(blob, f"{title}: BEV close-up with teacher boxes and the top-K candidates of the heads, and the camera crop at the marked box.", 1150, 656)
            + '<div style="flex:1;display:flex;flex-direction:column;gap:14px">'
            + small_card("看什麼", see) + small_card("這說明", means) + '</div></div>')
    notes = (f"Figure: eval/deck_detsem.py (detsem_{name}.png) from scripts/detsem_extract.py. Rule, fixed before looking at any frame: {rules}; numpy seed 0 draws one of {e['pool']}. "
             f"Candidates: each head's global top-K pedestrian candidates after the pilot's NMS (H0x s0's radius for all heads), K = {e['K']} on this split, as the pilot's rated comparisons use; "
             "a box counts as found when a candidate is within 1 m. Teacher boxes: OpenBox pseudo-GT as the pilot loads it; dashed = ignored by the 'short' rule. "
             "The camera crop is the raw fisheye frame with the pilot's position rectangle (2 m wide, ground to 1.7 m; self-calibrated extrinsics, about 1 degree): it marks position only. "
             "The sentence on what the crop shows is my reading, not a rating; the 'not' labels are the pilot's Claude ratings, with no human check. Development folds only.")
    return section(f"det-ex-{name}", body, notes, foot(d), tag=TAG)


def numbers(d: dict, blob: str) -> str:
    n = d["numbers"]
    g = n["gain"]
    ps = n["person_share"]
    body = (head("Explore · numbers · pedestrian 0–10 m, truth 'ignore' · exploratory", "H2 的增益在 test 也在，v3.1 地圖一樣；H3 多出來的多半是抄 teacher")
            + img(blob, "AP gains with 95% CIs for H1, H2 and H3 on validation and test; person share of each head's added boxes; recall on teacher boxes rated not.", 1664, 418)
            + f'<div style="display:flex;gap:20px">{card("AP 增益（vs H0）", f"H1：validation {ci(g["h1|xval|stored"])}，test {ci(g["h1|test|stored"])}。<br>H2：validation {ci(g["h2|xval|stored"])}，test {ci(g["h2|test|stored"])}。<br>H0 本身：validation {n["h0x_ap"]["xval"]:.3f}，test {n["h0x_ap"]["test"]:.3f}。")}'
            + card("抄 teacher 的檢查", f"多找到的框是人的比例：H1 {r2(ps['h1_gained']['p'])}、H2 {r2(ps['h2_gained']['p'])}，H0 自己找到的 {r2(ps['h0_matched']['p'])}。H3 比 H2 多找到的只有 <span style=\"color:{FP_TEXT['light']}\"><b>{r2(ps['h3_gained_over_h2']['p'])}</b></span>，評為 not 的 teacher 框打中率 {n['known_wrong_recall']['h3x_s0']['not']['recall']:.2f}（H2 {n['known_wrong_recall']['h2x_s0']['not']['recall']:.2f}）。H3 的 AP 再加 {ci(n['h3_vs_h2']['xval'])}，但 Stage 2 判 FAIL。") + '</div>')
    notes = ("Figure: eval/deck_detsem.py (detsem_numbers.png). Values from the committed files on explore/detection-semantics: detection-semantics-s1-bar.json and -s1-test.json (H1, H2 vs H0x, mean of the arm's seeds minus mean of H0x's three seeds; 95% paired block-bootstrap CIs), "
             "-s1-v31-bar.json and -s1-v31-test.json (the diamonds), -verdict-s2.json and -s2-test.json (H3 vs H2, person shares, known-box recall), -s1-rated.json (H1, H2 gained shares). "
             "Person shares are Claude ratings of sampled boxes (n shown), not human labels. Validation is two held locations (shadyside.central, ptbreeze); test is outdoor/fifth.")
    return section("det-numbers", body, notes, foot(d), pad="96px 128px 150px", tag=TAG)


def meaning(d: dict) -> str:
    n = d["numbers"]
    tr = n["test_rows"]
    veh = lambda row: f"{tr[row]['h0x_s0']['veh_0-10_teacher']:.2f} → {tr[row]['h2x_s0']['veh_0-10_teacher']:.2f}"
    body = (head("Explore · what it means and what it does not · exploratory", "相機語意進到 head 有真的幫助；但這是一個 fold、camera-based teacher、只有 Claude 評")
            + f'<div style="display:flex;gap:20px">{card("代表什麼", "「叫錯名字」限制行人 detection，而且不是唯一限制（也有找不到的）。凍結的相機射線特徵（H2）讓 head 找到更多行人；多找到的框九成以上是人，在沒訓練過的地點（fifth）也成立，換成別的時間的相機輸入，增益就消失。直接用 detection loss 微調 camnet（H3）會學到 teacher 的錯。")}'
            + card("不代表什麼", "一個 fold（fifth 的 adapter，seed 0），head 2–3 個 seed。Teacher 本身用相機（OpenBox），AP 是 teacher AP。手評全是 Claude，沒有人看過；Claude 和 Grounding DINO 看同一張圖，可能錯在同一處（海報、反光）。不在 Protocol v3 item 11 之內，不取代 Table 5。") + '</div>'
            + f'<div style="display:flex;gap:20px">{card("地圖與 final-trace", "原本的地圖來自用到 shadyside.west、edgewood 共 4,177 幀訓練的 CAPRA。v3.1 地圖（沒有這些幀）重做 Stage 0、1：同樣 PASS、同樣幅度。Stage 2 依事先的規則沒有重做。")}'
            + card("要小心", f"H2 只用 clean 特徵訓練，相機壞了也照樣相信它：test 上車輛 0–10 m AP，夜 S3 {veh('night_s3')}，煙 S3 {veh('smoke_s3')}（H0 → H2）。雨 S3 反而 {veh('rain_s3')}。下一步之一：Po-Lin 盲評 40 個 h1 樣本，這是 Claude 評分取代不了的檢查。", tone="dark") + '</div>')
    notes = ("Sources: docs/designs/detection-semantics.md 'Interpretation' and 'Not settled, or limits' on explore/detection-semantics; vehicle AP on degraded test rows from detection-semantics-s1-test.json 'rows' (X runs, seed 0, stored map). "
             "The 4,177 final-trace frames and the v3.1 re-check are from the same document. Nothing here is a claim or a formal result.")
    return section("det-meaning", body, notes, foot(d), tag=TAG)


def build(d: dict, blobs: dict) -> dict:
    out = {"det-question": question(d)}
    for name in ("gain", "miss", "copy", "wrong"):
        out[f"det-ex-{name}"] = example(d, name, blobs[f"detsem_{name}"])
    out["det-numbers"] = numbers(d, blobs["detsem_numbers"])
    out["det-meaning"] = meaning(d)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extract", required=True)
    ap.add_argument("--blobs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    made = build(json.load(open(Path(a.extract) / "detsem.json")), json.load(open(a.blobs)))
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
