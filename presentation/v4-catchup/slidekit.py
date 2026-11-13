"""Markup helpers for the catch-up deck: same visual system as the oral teaching deck (Fusion Look: Fira Sans, slate title bar, cards, pills).
Every style is inline from the Slides subset (px lengths, hex colours, no classes)."""
import html
from pathlib import Path

INK, MUT, BAR, CARD = "#23373B", "#5C6470", "#8A9099", "#EEF1F2"
TEAL, ORANGE, PURPLE, RED, BLUE, GREEN = "#0B7285", "#C2410C", "#8B4DC3", "#F0505A", "#1D68FF", "#009E81"
FONT = "'Fira Sans', 'Noto Sans TC', 'Noto Sans CJK TC', Arial, sans-serif"
FIGS = Path(__file__).resolve().parent / "figs"

BLOBS = {  # figure -> uploaded asset url (artifact 7TWmT6dWux3ayp2zhs1EjR)
    "agree": "f5a3a3a0c8ce7d4ec39a35d8896a4d67", "c2grid": "a5605f0870bb4f5b215f63377919febd", "latency": "9647546fa47869e78d9b5ff46ea5a44b",
    "metabev": "630d11cf8143728c82475117adf05bb9", "probe": "009b0924ccb870f3d2322384f82fcf20", "rainnorm": "6ff5d92f480318083106892d9bc67b71",
    "selector": "47b93fb1dde257dc29b4ce0094479688", "spread": "c09fb562c34627ea3b68ac9108c612e8", "whofails": "fd783cbc52c28eea7da72c15f344931b",
    "t_heat": "aea1a9a56732fdddaa4966da09be391c", "t_curves": "32d17ba0ff1451cb333fe5c0e3b51c9b", "t_real": "60dd8e9735d93b334d2e729f35e91c37",
    "grt_vru": "41b1f4339fd941e12151b071a6ad3c36", "detqual_picks": "c031338a6c6de969a161036855379474", "real_night_frame_crop": "92b793fbcabc69ffc435b1de9eb16af3", "real_day_frame_crop": "c8c2a881f45daa823a1338f16d0cdb32", "rainsample": "6353a7fb3f526d112efcc553cd644eec",
}

TAGS = {  # evidence label -> (text, width)
    "pre": "PRE-REGISTERED", "dev": "DEV-FOLD DESCRIPTIVE", "exp": "EXPLORATORY", "real": "REAL", "pend": "PENDING", "mix": "SIMULATED + REAL",
    "added": "ADDED AFTER READOUT", "derived": "DERIVED HERE",
}


def esc(t):
    return html.escape(t, quote=False)


def M(t=""):  # measured marker
    return f'<b style="color:{TEAL}">Measured:</b> {t}'


def H(t=""):  # hypothesis marker
    return f'<b style="color:{ORANGE}">Hypothesis:</b> {t}'


def NX(t=""):
    return f'<b style="color:{INK}">Next:</b> {t}'


def p(t, size=28, color=INK, weight=400, lh=1.35, extra=""):
    return f'<p style="font-size:{size}px;line-height:{lh};color:{color};font-weight:{weight};{extra}">{t}</p>'


def card(label, body, color=TEAL, size=26, width=None, grow=False):
    w = f"width:{width}px;" if width else ""
    g = "flex:1;" if grow else ""
    return (f'<div style="{w}{g}background:{CARD};border-left:8px solid {color};padding:14px 22px;display:flex;flex-direction:column;gap:6px">'
            f'<p style="font-size:24px;font-weight:600;color:{color if color != TEAL else TEAL}">{label}</p>'
            f'<p style="font-size:{size}px;line-height:1.3;color:{INK}">{body}</p></div>')


def card_list(label, items, color=TEAL, size=26, width=None):
    w = f"width:{width}px;" if width else ""
    lis = "".join(f"<li>{i}</li>" for i in items)
    return (f'<div style="{w}background:{CARD};border-left:8px solid {color};padding:14px 22px;display:flex;flex-direction:column;gap:6px">'
            f'<p style="font-size:24px;font-weight:600;color:{color}">{label}</p>'
            f'<ul style="font-size:{size}px;line-height:1.3;color:{INK}">{lis}</ul></div>')


def warn(body, size=26, width=None):
    w = f"width:{width}px;" if width else ""
    return f'<div style="{w}border:3px dashed {ORANGE};padding:12px 20px"><p style="font-size:{size}px;line-height:1.3;color:{ORANGE}">{body}</p></div>'


def table(headers, rows, widths, size=24, aligns=None, bold_first=False):
    th = "".join(f'<th style="width:{w}%;text-align:left">{h}</th>' for h, w in zip(headers, widths))
    trs = [f"<tr>{th}</tr>"]
    for r in rows:
        tds = "".join(f"<td>{c}</td>" for c in r)
        trs.append(f"<tr>{tds}</tr>")
    return f'<table style="font-size:{size}px;color:{INK}">' + "".join(trs) + "</table>"


def img(name, width, alt, ratio=None):
    from PIL import Image
    f = FIGS / f"{name}.png"
    w, h = Image.open(f).size
    height = round(width * h / w)
    return f'<img src="/_blob/{BLOBS[name]}" alt="{esc(alt)}" style="width:{width}px;height:{height}px;object-fit:contain">', height


def row(*cols, gap=40, align="flex-start"):
    return f'<div style="display:flex;flex-direction:row;gap:{gap}px;align-items:{align}">' + "".join(cols) + "</div>"


def col(*items, gap=14, width=None, extra=""):
    w = f"width:{width}px;" if width else ""
    return f'<div style="{w}display:flex;flex-direction:column;gap:{gap}px;{extra}">' + "".join(items) + "</div>"


def slide(sid, title, body, n, total, source="", notes="", tag=None, pad_top=176, gap=20):
    """One section: slate title bar, progress stripe, body flow, source line (left) and page label (right)."""
    tw = 1696
    tagh = ""
    if tag:
        txt = TAGS.get(tag, tag)
        w = len(txt) * 19 + 44
        tagh = (f'<p style="position:absolute;left:{1808 - w}px;top:42px;width:{w}px;font-size:28px;font-weight:600;color:{INK};'
                f'background:#FAFAFA;padding:6px 0;text-align:center">{txt}</p>')
        tw = 1808 - w - 112 - 24
    L = len(title)
    two = L * 20.7 > tw
    fs = 52 if L * 24.5 <= tw else 44
    top = 22 if two else (40 if fs == 52 else 46)
    prog = round(n / total * 1920)
    return (f'<section id="{sid}" data-transition="fade" style="background:#FFFFFF;color:{INK};font-family:{FONT};padding:{pad_top}px 112px 140px;'
            f'display:flex;flex-direction:column;gap:{gap}px">\n'
            f'<div style="position:absolute;left:0;top:0;width:1920px;height:136px;background:{INK}"></div>\n'
            f'<h2 style="position:absolute;left:112px;top:{top}px;width:{tw}px;font-size:{fs}px;font-weight:500;line-height:1.15;color:#FAFAFA">{esc(title)}</h2>\n'
            f'{tagh}\n'
            f'<div style="position:absolute;left:0;top:136px;width:{prog}px;height:6px;background:{BAR}"></div>\n'
            f'{body}\n'
            f'<p style="position:absolute;left:112px;bottom:44px;width:1450px;font-size:24px;color:{MUT}">{source}</p>\n'
            f'<p style="position:absolute;right:112px;bottom:44px;width:160px;font-size:24px;color:{INK};text-align:right">{n} / {total}</p>\n'
            f'<aside>{esc(notes)}</aside>\n</section>\n')
