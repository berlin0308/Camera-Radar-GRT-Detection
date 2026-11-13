"""Local render check of the catch-up deck: every slide of the deck's project folder (DECK_PROJECT) as a 1920x1080 PNG, plus a contact sheet.

The Claude Slides runtime is not available on the server, so each slide's <section> is wrapped in a plain HTML page (images pointed at figs/, Fira Sans from
local files, x-shape / table / hr given browser equivalents) and screenshotted with headless Firefox. It is an approximation of the runtime's layout
(same flex / absolute subset), good enough to find overflow, clipped text and empty figures.

  envs/grt/bin/python presentation/v4-catchup/render_deck.py --font-dir <Fira Sans ttf folder> --out <folder for pngs> [--only id ...]
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DECK = Path(__import__("os").environ.get("DECK_PROJECT", HERE / "deck/project"))
FIGS = HERE / "figs"
sys.path.insert(0, str(HERE))
from slidekit import BLOBS as _B  # noqa: E402

BLOBS = {v: f"{k}.png" for k, v in _B.items()}  # asset id -> figs file
EXTRA = {}  # asset id -> file for frames added after the first upload (filled from teach-deck/blobs.json when present)


def page(section: str, font_dir: Path) -> str:
    fonts = "".join(f'@font-face{{font-family:"Fira Sans";font-weight:{w};src:url("file://{font_dir / f}")}}' for w, f in (("300 400", "fira_1.ttf"), ("500 700", "fira_bold.ttf")))
    css = (fonts + "html,body{margin:0;background:#888}section{position:relative;width:1920px;height:1080px;box-sizing:border-box;overflow:hidden}"
           "h1,h2,h3,p,ul,ol,hr{margin:0}aside{display:none}x-shape{display:block}x-shape[kind=ellipse]{border-radius:50%}x-shape[kind=diamond]{transform:rotate(45deg)}"
           "table{border-collapse:collapse;width:100%}th,td{padding:0.35em 0.6em;border-bottom:1px solid #D5DADD;vertical-align:top}th{border-bottom:2px solid #23373B}hr{border:0}")
    return f"<!doctype html><meta charset=utf-8><style>{css}</style>{section}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--font-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--sheet", help="write the contact sheet here (default <out>/contact.png)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    blobs = dict(BLOBS)
    extra = DECK.parent / "blobs.json"
    if extra.exists():
        blobs.update(json.load(open(extra)))
    order = json.load(open(DECK / "deck.json"))["order"]
    shots = []
    for sid in order:
        if a.only and sid not in a.only:
            continue
        sec = (DECK / "slides" / f"{sid}.html").read_text()
        sec = re.sub(r"/_blob/([0-9a-f]{32})", lambda m: f"file://{FIGS / blobs[m.group(1)]}" if m.group(1) in blobs else m.group(0), sec)
        html = out / f"{sid}.html"
        html.write_text(page(sec, Path(a.font_dir)))
        png = out / f"{sid}.png"
        subprocess.run(["/usr/bin/firefox", "--headless", "--screenshot", str(png), "--window-size=1920,1080", f"file://{html}"], check=True, capture_output=True, timeout=120)
        shots.append((sid, png))
        print("rendered", sid)
    # contact sheet: 4 columns of 480 x 270 thumbnails with the slide id
    cols, tw, th = 4, 480, 270
    rows = -(-len(shots) // cols)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * 8, rows * (th + 30) + 8), "#EEF1F2")
    d = ImageDraw.Draw(sheet)
    for i, (sid, png) in enumerate(shots):
        im = Image.open(png).convert("RGB").crop((0, 0, 1920, 1080)).resize((tw, th))
        x, y = 8 + (i % cols) * (tw + 8), 8 + (i // cols) * (th + 30)
        sheet.paste(im, (x, y + 24))
        d.text((x, y + 4), f"{i + 1} {sid}", fill="#23373B")
    sheet.save(a.sheet or out / "contact.png")
    print("wrote", a.sheet or out / "contact.png")


if __name__ == "__main__":
    main()
