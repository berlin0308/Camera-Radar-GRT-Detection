"""Yihao's motion labelling sheet: one self-contained offline HTML file (images embedded). Order: rubric -> ten worked examples -> gold gate (scored in the page,
pass / fail) -> audit section. A blind sample of the Claude-labelled items: Yihao never sees Claude's answer or the automatic speed; items are shuffled, ids are opaque.
Progress is kept in localStorage; Export writes a JSON (or CSV) file he sends back; detect/motion_score.py reads it.

  gold    docs/designs/motion-rubric/gold_chosen.json (answers confirmed by Po-Lin through main) -> $IQ1M_DATA/labels/motion_v5/sheet/motion_sheet_gold.html
  audit   adds the audit section (200 items, stratified by class x Claude's answer) -> motion_sheet.html and audit_key.json (id -> Claude's answer, for the scorer only)

  IQ1M_DATA=.../data_s4 envs/grt/bin/python detect/motion_sheet.py gold
"""
import argparse
import base64
import html
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from detect.motion_rubric_v1 import ANSWERS, EXAMPLE_D, EXAMPLES, GLOSS, INTRO, RULES  # noqa: E402

SHEET_VERSION = "motion-sheet-v1"
GATE_MIN = 9                                  # of 10; his first det-v1 gate was 6 of 10 (waived), the bar here is 9
SALT = "motion-v5-gate"
AUDIT_N, AUDIT_SEED = 200, 71
DOC = REPO / "docs/designs/motion-rubric"


def cyrb53(s: str, seed: int = 0) -> int:
    """The 53-bit string hash cyrb53, the same function as in the page (the gold answers are stored hashed, so view-source does not show them)."""
    m = 0xFFFFFFFF
    h1, h2 = (0xDEADBEEF ^ seed) & m, (0x41C6CE57 ^ seed) & m
    for ch in s:
        c = ord(ch)
        h1 = (((h1 ^ c) * 2654435761) & m)
        h2 = (((h2 ^ c) * 1597334677) & m)
    h1 = ((((h1 ^ (h1 >> 16)) * 2246822507) & m) ^ (((h2 ^ (h2 >> 13)) * 3266489909) & m)) & m
    h2 = ((((h2 ^ (h2 >> 16)) * 2246822507) & m) ^ (((h1 ^ (h1 >> 13)) * 3266489909) & m)) & m
    return 4294967296 * (2097151 & h2) + (h1 >> 0)


def gold_hash(item_id: str, answer: str) -> int:
    return cyrb53(f"{SALT}:{item_id}:{answer}")


def data_uri(path: Path, media: str) -> str:
    return f"data:{media};base64," + base64.b64encode(path.read_bytes()).decode()


def item_payload(item_id: str, folder: Path) -> dict:
    return {"id": item_id, "cam": data_uri(folder / f"{item_id}_cam.jpg", "image/jpeg"), "bev": data_uri(folder / f"{item_id}_bev.png", "image/png")}


def rubric_html() -> str:
    e = html.escape
    out = [f"<p>{e(INTRO[0])}</p><p class=zh>{e(INTRO[1])}</p>"]
    for rid, en, cn in RULES:
        out.append(f"<div class=rule><b>{rid}</b> {e(en)}<p class=zh>{e(cn)}</p></div>")
    out.append("<table class=bands><tr><th>displacement D over 2 s</th><th>answer</th></tr>"
               "<tr><td>box not on a real person or vehicle, or a person inside a vehicle / 框不是真的人車，或人在車內</td><td>ignore</td></tr>"
               "<tr><td>0 - 0.5 m</td><td>stopped</td></tr><tr><td>0.5 - 1.0 m</td><td>unsure</td></tr>"
               "<tr><td>1.0 - 1.4 m</td><td>unsure; moving if the walking posture is clear (persons only) / 走路姿態明確（僅限人）才 moving</td></tr>"
               "<tr><td>1.4 m or more</td><td>moving</td></tr><tr><td>hidden for part of the window, box may have jumped, or in doubt / 被遮住、框可能跳掉、或有疑慮</td><td>unsure</td></tr></table>")
    return "".join(out)


def examples_payload() -> list:
    out = []
    for cid, ans, why in EXAMPLES:
        d = item_payload(cid, DOC / "candidates")
        out.append({**d, "answer": ans, "reason": why, "d": EXAMPLE_D[cid]})
    return out


def gold_payload() -> list:
    rows = json.load(open(DOC / "gold_chosen.json"))
    out = []
    for r in rows:
        d = item_payload(r["id"], DOC / "gold")
        d["h"] = gold_hash(r["id"], r["proposed"])
        out.append(d)
    return out


def audit_sample(claude: dict, key: dict, n: int = AUDIT_N, seed: int = AUDIT_SEED) -> list:
    """Stratified by class x Claude's answer: equal quotas, a stratum with fewer items gives all of them and the remainder is shared out over the larger strata; shuffled."""
    import numpy as np
    strata = {}
    for i, c in claude.items():
        if c["answer"] in ANSWERS:
            strata.setdefault((key[i]["group"], c["answer"]), []).append(i)
    rng = np.random.default_rng(seed)
    quota = {s: 0 for s in strata}
    left = n
    while left > 0:
        open_ = [s for s in strata if quota[s] < len(strata[s])]
        if not open_:
            break
        share = max(left // len(open_), 1)
        for s in open_:
            give = min(share, len(strata[s]) - quota[s], left)
            quota[s] += give
            left -= give
            if left == 0:
                break
    picked = []
    for s, ids in sorted(strata.items()):
        ids = sorted(ids)
        picked += [ids[j] for j in rng.permutation(len(ids))[:quota[s]]]
    return [picked[j] for j in rng.permutation(len(picked))]


TEMPLATE = (Path(__file__).with_name("motion_sheet.html")).read_text() if Path(__file__).with_name("motion_sheet.html").exists() else ""


def build(out: Path, audit_ids: list | None, img_dir: Path | None) -> None:
    payload = {"sheet_id": SHEET_VERSION + ("-audit" if audit_ids else "-gold"), "gate_min": GATE_MIN, "salt": SALT, "answers": list(ANSWERS), "gloss": GLOSS,
               "examples": examples_payload(), "gold": gold_payload(), "audit": [item_payload(i, img_dir) for i in (audit_ids or [])], "rubric": rubric_html()}
    page = TEMPLATE.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(out, f"{out.stat().st_size / 1e6:.1f} MB", len(payload["gold"]), "gold,", len(payload["audit"]), "audit")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["gold", "audit"])
    a = ap.parse_args()
    from iq1m_paths import DATA
    base = Path(DATA) / "labels/motion_v5"
    if a.cmd == "gold":
        build(base / "sheet/motion_sheet_gold.html", None, None)
        return
    claude = json.load(open(base / "claude/claude.json"))
    key = json.load(open(base / "key.json"))["items"]
    ids = audit_sample(claude, key)
    json.dump({i: {"claude": claude[i]["answer"], "group": key[i]["group"], "source": key[i]["source"], "fold": key[i]["fold"]} for i in ids}, open(base / "sheet/audit_key.json", "w"))
    build(base / "sheet/motion_sheet.html", ids, base / "images")


if __name__ == "__main__":
    main()
