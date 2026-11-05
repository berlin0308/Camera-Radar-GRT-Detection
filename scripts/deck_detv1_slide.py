"""MSCV Capstone Notebook, 2026-11-06: one decision-record slide for the det-v1 detection protocol (Table 5).

  python scripts/deck_detv1_slide.py --out <new slides dir>

Writes det-v1-decision.html. Source: docs/designs/detection-protocol.md on eng/detection-protocol (design PR #10, commit
6a9aed0), decided 2026-11-06 (relayed by main). Every number on the slide is copied from that document; the notes say where.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.style import GOOD, MUTED  # noqa: E402
from scripts.deck_latest import CARD, INK_, LINE, SOFT, card, head, section  # noqa: E402

SID = "det-v1-decision"
TAG = "decision record"
DOC = "docs/designs/detection-protocol.md"
COMMIT = "6a9aed0"


def node(title: str, lines: list, width: int, tone: str = "light") -> str:
    """One box of the label-flow diagram: a 26 px title and 24 px lines."""
    bg, border, fg, sub = {"light": (CARD, f"1px solid {LINE}", INK_, SOFT),
                           "good": (CARD, f"3px solid {GOOD['light']}", INK_, SOFT),
                           "dark": (INK_, f"1px solid {INK_}", "#F6F4EF", "#C9D2DC"),
                           "muted": (CARD, f"2px dashed {MUTED['light']}", INK_, SOFT)}[tone]
    body = "".join(f'<p style="font-size:24px;line-height:1.3;color:{sub}">{s}</p>' for s in lines)
    return (f'<div style="width:{width}px;flex:none;display:flex;flex-direction:column;gap:4px;background:{bg};border:{border};'
            f'border-radius:12px;padding:12px 16px"><p style="font-size:26px;font-weight:600;line-height:1.25;color:{fg}">{title}</p>{body}</div>')


def arrow() -> str:
    return (f'<svg viewBox="0 0 40 24" width="40" height="24" style="flex:none" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">'
            f'<path d="M2 12 H30 M24 4 L34 12 L24 20" fill="none" stroke="{MUTED["light"]}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>')


def flow() -> str:
    """Candidates -> Claude (blind) -> routing -> Po-Lin's blind audits -> frozen label set."""
    routing = ('<div style="width:440px;flex:none;display:flex;flex-direction:column;gap:8px">'
               + node("✓ <code>high</code> → 接受", [], 440, "good")
               + node("不確定 · VRU &lt; 10 m", ["→ Po-Lin 審核（≈ 540 個）"], 440, "dark")
               + node("其他不確定", ["teacher 框 → ignore；候選 → 丟掉"], 440, "muted")
               + "</div>")
    cols = [node("候選框", ["OpenBox teacher", "+ VoxelNeXt-only"], 262),
            node("Claude 盲標", ["7 種標籤 + 信心", "看不到來源與分數"], 262),
            routing,
            node("Po-Lin 盲審", ["180 框 · 6 層", "≤ 1 錯 / 30", "60 幀 → GT recall"], 262),
            node("det-gt-v1-dev", ["版本固定", "→ Table 5"], 262)]
    return ('<div style="display:flex;align-items:center;justify-content:space-between;width:1664px" role="img" '
            'aria-label="Label flow: candidate boxes, blind Claude labels, routing by confidence, Po-Lin\'s blind audits, frozen label set">'
            + arrow().join(cols) + "</div>")


def slide() -> str:
    why = ("OpenBox 把海報、車裡的人、反光都叫 pedestrian。98 個有爭議的框，以 Po-Lin 為準：Claude 一致率 0.86（κ 0.77），"
           "OpenBox 0.71（κ 0.39）。<br>舊的 2 m 中心規則把整台車算成漏掉：17 台「漏掉」的真車，15 台在 2.0–3.2 m 內就有 "
           "OpenBox 框，多半是同一台車的表面框。")
    metric = ("<b>計分</b>：VRU、車輛。<b>Ignore</b>：車裡的人、可見 &lt; 0.5 m 的 VRU、未解決的框。<b>算 FP</b>：海報、反光、結構。"
              "<br><b>匹配</b>：VRU 中心 &lt; 1.0 m；車輛到 GT footprint &lt; 2.5 m。<br><b>主指標</b>：0–10 m AP；另報 0.1 FP/幀 "
              "的 recall、對無感測器 prior 的 skill。Paired block bootstrap，每個 dev fold 都要成立。")
    plan = ("Non-goal 改成「不手畫 3D 框」，並修改 Protocol v3 item 11。<br>Phase A（CPU，11/20 前）進行中：標註、盲審、"
            "用現有 head 做暫時的 Table 5。<br>B1–B2 ≈ 5 GPU-h（含 coupling check）；要不要重訓 head，B2 之後決定。")
    body = (head("Decision record · 11/06 · Table 5 detection protocol det-v1", "決定：Table 5 的偵測 GT 與計分改用 det-v1")
            + flow()
            + '<div style="display:flex;gap:20px">' + card("為什麼改", why) + card("類別與指標", metric)
            + card("計畫變更 · 狀態", plan, tone="dark") + "</div>")
    notes = (f"Decision record, 2026-11-06. Source: {DOC} on eng/detection-protocol (design PR #10, commit {COMMIT}); decided 11/06 as relayed "
             "by main; the document at that commit still reads 'design only', and Phase A's status is main's. Numbers: labeller agreement "
             "§1.3 (98 contested boxes, Po-Lin as reference); vehicle pilot §1.4 (15 of the 17 real vehicles have an OpenBox vehicle 2.0-3.2 m "
             "from the VoxelNeXt centre, 9 of them with the OpenBox centre inside the VoxelNeXt box; 2 of 20 look like real misses; 40 labels, "
             "Claude only); classes and final states §2.3; routing and the ~540 queue §3.3-3.4; audits §3.6; matching §4.1; metrics §4.2-4.6; "
             "statistics §4.8; plan change §8 D1; budget §7.4 (B1 ~1.7 + B2 ~3 GPU-h). Nothing here is a result.")
    foot = f"DECISION RECORD 11/06 · det-v1 · {DOC} · PR #10 @ {COMMIT}"
    return section(SID, body, notes, foot, tag=TAG)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="a new folder")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=False)
    (out / f"{SID}.html").write_text(slide())
    print(out / f"{SID}.html")


if __name__ == "__main__":
    main()
