"""Motion rubric v1 (2026-11-11): the rules, their Chinese gloss, the ten worked examples and the Claude prompt. One source for rubric.md, Yihao's sheet and the
Claude pass; `python detect/motion_rubric_v1.py` rewrites docs/designs/motion-rubric/rubric.md from it (a test checks that the file is in sync).

Changes from the pilot's draft (Po-Lin via main, 11/11): ignore also covers a box that is not on a real person or vehicle (poster, reflection); a tolerance band at
the boundaries (0.5-0.7 m and 1.0-1.4 m); m02 and m11 become moving. The thresholds are ASSUMED (no measurement behind them).
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs/designs/motion-rubric"
ANSWERS = ("moving", "stopped", "unsure", "ignore")
STOPPED_M, UNSURE_TOP_M, WALK_BAND_M, MOVING_M = 0.5, 1.0, 1.4, 1.4

INTRO = ("You judge one object in a 2 s window (t-1 s to t+1 s): the person or vehicle inside the yellow box. Give one of four answers: moving, stopped, unsure, ignore.",
         "在 2 秒的時間窗內（t-1 s 到 t+1 s）判斷黃框裡的人或車：回答 moving、stopped、unsure、ignore 其中之一。")

# (id, English, Chinese gloss)
RULES = [
    ("R1", "What you see. Each item has two images. Camera crops at t-1 s, t and t+1 s (left to right, one fixed window, the yellow box where a detector put it; a frame marked \"no teacher box\" has no yellow box, which says nothing about the object's motion). A top-down map in the camera's frame at t with the camera's own motion removed: forward is up, grid lines are 1 m apart, yellow dots are the object's positions every 0.2 s, yellow rectangles its footprint at t-1 s, t and t+1 s, the green line the camera's path, gray cells the static scene seen in the three frames.",
     "每題兩張圖：t-1 s、t、t+1 s 的相機裁切（同一視窗，黃框是偵測器的框；標「no teacher box」的那格沒有黃框，這不代表物體有沒有動），以及已扣除相機自身運動的俯視圖（上為前方、格線 1 m、黃點每 0.2 s 一個、黃色長方形為 t-1 s／t／t+1 s 的足跡、綠線為相機軌跡、灰點為三個畫面中的靜態場景）。"),
    ("R2", "Measure the displacement D of the object over the 2 s against the static scene (buildings, road, parked cars, poles) and the 1 m grid. Never use its position in the image: the camera is carried by a person or a bike, it moves and it turns. An object that stays at the same place in the image may be walking with the camera (moving); an object that sweeps across the image may stand still while the camera turns (stopped).",
     "用靜態場景（建築、路面、停著的車、電線桿）和 1 m 格線，量物體在 2 秒內的位移 D。不要用它在影像中的位置：相機由人或單車攜帶，會移動也會轉向。影像中位置不變的物體可能是跟著相機一起走（moving）；在影像中掃過去的物體可能是站著不動、只是相機在轉（stopped）。"),
    ("R3", "ignore comes first. Answer ignore when the box is not on a real person or vehicle (an advertising poster or picture of a person, a reflection in a window, a statue, a shadow), or when the person is inside a vehicle (a driver or passenger in a car, a van or a bus).",
     "先判 ignore：框不是在真的人或車上（廣告海報或人像圖片、玻璃反射、雕像、影子），或人在車子裡（車、廂型車、巴士內的駕駛或乘客），回答 ignore。"),
    ("R4", "stopped: D is 0.5 m or less. Standing, waiting, sitting, turning on the spot, waving, holding a bike, a parked car, a car waiting at a light are all stopped, even if the box or the body sways a little.",
     "stopped：D 不超過 0.5 m。站著、等候、坐著、原地轉身、揮手、牽著單車、停好的車、等紅燈的車都算 stopped，即使框或身體有一點晃動。"),
    ("R5", "moving: D is 1.4 m or more.",
     "moving：D 達 1.4 m 以上。"),
    ("R6", "Tolerance bands, so that a noisy reading does not decide the answer. D from 0.5 m up to 1.0 m: unsure. D from 1.0 m up to 1.4 m: unsure, unless the walking posture is clear (a stride, swinging arms, a lean into the direction of travel on at least two of the three frames), then moving. A vehicle between 1.0 m and 1.4 m is unsure.",
     "容忍帶，避免單次雜訊決定答案。D 在 0.5–1.0 m：unsure。D 在 1.0–1.4 m：unsure，除非走路姿態明確（至少兩個畫面中看得到跨步、擺臂、身體朝行進方向前傾），那就 moving。車輛位移在 1.0–1.4 m 一律 unsure。"),
    ("R7", "When in doubt, unsure: the object is hidden for part of the window so you cannot see where it was at t-1 s or t+1 s; in a crowd the box may have jumped to another person; fewer than two usable frames; the answer would hang on a single reading you do not trust.",
     "有疑慮就 unsure：物體在時間窗內有一段被遮住、看不出 t-1 s 或 t+1 s 時在哪；人群中框可能跳到別人身上；可用畫面少於兩格；答案只取決於一個你不信任的讀數。"),
    ("R8", "Only the object in the yellow box counts. Judge its motion, not that of the people or cars around it.",
     "只看黃框裡的物體，不看周圍人或車的動作。"),
]

# (card id of docs/designs/motion-rubric/candidates, answer, one-line reason); main's pick 11/11
EXAMPLES = [
    ("m04", "moving", "Walks along the far kerb: its dots cover about 2 m against the static scene and the grid, although the rig walks too."),
    ("m12", "moving", "A car coming along the kerbside lane: its dots cover more than 10 m."),
    ("m20", "moving", "Walks ahead of the rig at the rig's pace, so it hardly moves in the image, but its dots cover about 3 m on the grid."),
    ("m11", "moving", "A walker beside people who stand: the walking posture is clear on all three frames and its dots cover about 2 m."),
    ("m19", "stopped", "Waits at the kerb: the dots stay together, well under 0.5 m."),
    ("m26", "stopped", "A parked car: the rig drives past it, but its box does not move on the grid."),
    ("m22", "stopped", "Stands still while the rig turns: it sweeps across the image, but its dots stay together on the grid."),
    ("m25", "unsure", "Shifts about 0.7 m at a shop front: in the 0.5-1.0 m band."),
    ("m24", "unsure", "Hidden behind the building corner at t, seen again at +1 s: occluded for part of the window."),
    ("m23", "ignore", "The box is in the rear window of a van: a person inside a vehicle."),
]

EXAMPLE_D = {"m04": 2.0, "m12": 12.0, "m20": 3.0, "m11": 2.0, "m19": 0.1, "m26": 0.2, "m22": 0.3, "m25": 0.7, "m24": None, "m23": None}   # displacement read off the grid by eye, for the few-shot answers
GLOSS = {"moving": "moving 在動", "stopped": "stopped 沒動", "unsure": "unsure 不確定", "ignore": "ignore 忽略"}
REPLY = ('Reply with one JSON object and nothing else: {"answer": "moving" | "stopped" | "unsure" | "ignore", '
         '"displacement_m": <your estimate of the object\'s displacement over the 2 s in metres, or null>, "reason": "<one sentence>"}')


def rubric_text(zh: bool = False) -> str:
    """The rules as plain text (the Claude prompt uses the English one)."""
    out = [INTRO[1] if zh else INTRO[0]]
    for rid, en, cn in RULES:
        out.append(f"{rid}. {cn if zh else en}")
    return "\n\n".join(out)


def system_prompt() -> str:
    return "You label the motion of one object from a short clip, following a written rubric.\n\n" + rubric_text() + "\n\n" + REPLY


def markdown() -> str:
    md = ["# Motion rubric v1 (2026-11-11)", "",
          "Moving / stopped / unsure / ignore for one box over a 2 s window. English first, a short Chinese gloss under each rule. Thresholds are ASSUMED (no measurement behind them); the tolerance bands come from the 11/11 pilot (`candidates/pilot.json`). Source: `detect/motion_rubric_v1.py`; rewrite this file with `python detect/motion_rubric_v1.py`.", "",
          INTRO[0], "", INTRO[1], ""]
    for rid, en, cn in RULES:
        md += [f"**{rid}.** {en}", "", f"{cn}", ""]
    md += ["## Summary of the thresholds", "",
           "| D, displacement over 2 s | answer |", "|---|---|",
           f"| box not on a real person or vehicle, or a person inside a vehicle | ignore |",
           f"| 0 to {STOPPED_M} m | stopped |",
           f"| {STOPPED_M} to {UNSURE_TOP_M} m | unsure |",
           f"| {UNSURE_TOP_M} to {WALK_BAND_M} m | unsure; moving if the walking posture is clear (persons only) |",
           f"| {MOVING_M} m or more | moving |",
           "| hidden for part of the window, box may have jumped, or in doubt | unsure |", "",
           "The boundary between the bands is read as: 0.5 m is stopped, 1.0 m and 1.4 m are in the band above them (the brief gave only the two bands 0.5-0.7 m and 1.0-1.4 m; 0.7-1.0 m was already unsure under the draft rule 0.6 / 1.2 m, so the bands join up).", "",
           "## The ten worked examples (cards of `candidates/`)", "", "| card | answer | reason |", "|---|---|---|"]
    for cid, ans, why in EXAMPLES:
        md.append(f"| {cid} | {ans} | {why} |")
    md += ["", "The automatic speed of a card is never shown to a labeller or to Claude."]
    return "\n".join(md) + "\n"


def main() -> None:
    (DOC / "rubric.md").write_text(markdown())
    print("wrote", DOC / "rubric.md")


if __name__ == "__main__":
    sys.exit(main())
