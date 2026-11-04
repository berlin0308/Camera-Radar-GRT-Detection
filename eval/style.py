"""Design tokens and the matplotlib style of the capstone: meaning decides appearance. Rules and examples: docs/design-system.md.

  from eval.style import apply, sensor_color, line_kwargs, ink, FP
  apply("light")                                   # or "dark": rcParams, no other side effect
  ax.plot(x, y, **line_kwargs("CAPRA (R+C)", "light"))

One colour per sensor or sensor mix, the same on every background. What flips with the background is ink (GT, text, grid),
neutrals (TP, severity ramp, unresolved) and the error orange. The palette was picked by Po-Lin on 2026-11-05 (option C,
"warm means radar"; sensor colours shared by light and dark; R+C+L left at the recommended wine). Do not tune a value by eye:
`python -m eval.style` re-runs the checks, and tests/test_style.py pins every hex so a change is a deliberate edit.
"""
import math

# -- sensors and sensor mixes: identity colours, the same on light and dark ------------------------------------------
SENSORS = {
    "R": "#F0505A",       # radar: the anchor, the only warm sensor
    "C": "#1D68FF",       # camera
    "L": "#009E81",       # LiDAR
    "R+C": "#8B4DC3",     # red + blue = purple
    "C+L": "#5996D6",     # rarely drawn
    "R+C+L": "#A84168",   # all three: wine, still warm because radar is in it
}
ORDER = ("R", "C", "L", "R+C", "C+L", "R+C+L")
SENSOR_NAME = {"R": "radar", "C": "camera", "L": "LiDAR", "R+C": "radar + camera", "C+L": "camera + LiDAR", "R+C+L": "radar + camera + LiDAR"}
# the recipe of a mix, for stripes in legends and large areas (see mix_patch)
RECIPE = {"R+C": ("R", "C"), "C+L": ("C", "L"), "R+C+L": ("R", "C", "L")}

# -- per background --------------------------------------------------------------------------------------------------
SURFACE = {"light": "#FFFFFF", "dark": "#161A20"}
INK = {"light": "#111111", "dark": "#F4F3EE"}      # GT, FN and primary text: black on light, white on dark
MUTED = {"light": "#5C6470", "dark": "#A4ACB6"}    # secondary text, "neither", no-sensor baselines
GRID = {"light": "#E4E6E8", "dark": "#303741"}
TP = {"light": "#6B95A0", "dark": "#5E8793"}       # predicted, GT within the tolerance: recedes
FP = {"light": "#E8590C", "dark": "#FF8A3D"}       # predicted, no GT near: error orange
GOOD = {"light": "#0B7285", "dark": "#3BB8CE"}     # pass, always with a check mark
BAD = FP                                           # below the fixed map, always with a cross
FP_TEXT = {"light": "#C2410C", "dark": "#FF8A3D"}  # error orange for text and thin strokes on a light surface (5.2:1 on white, 4.7:1 on the deck cream); FP itself is for fills and marks
UNRESOLVED = {"light": "#8A9099", "dark": "#7D858F"}  # CI touches zero, always with a question mark
SEVERITY = {                                       # S1..S4, one hue, light to dark on light, dark to light on dark
    "light": ("#A9B4BF", "#7F8E9C", "#546475", "#223040"),
    "dark": ("#46525E", "#73818F", "#A3AFBB", "#DCE3EA"),
}
CONDITION = {                                      # labels and one-line-per-condition charts only; never for methods
    "light": {"clean": "#111111", "night": "#2F2A7C", "rain": "#1F7FBF", "snow": "#5FB3CE", "smoke": "#7F858C", "mud": "#8A5A2B"},
    "dark": {"clean": "#F4F3EE", "night": "#B3A6FF", "rain": "#3FA0E0", "snow": "#A8DDEE", "smoke": "#9AA1A8", "mud": "#C9935C"},
}
CONDITION_MARKER = {"clean": "o", "night": "s", "rain": "^", "snow": "*", "smoke": "D", "mud": "X"}
GATE_STATE = {"pass": ("good", "✓"), "below": ("bad", "×"), "unresolved": ("unresolved", "?"), "reference": (None, "R")}

# -- methods: colour says which sensors it uses, weight and line style say which method ------------------------------
# role: ours (stands out), base (named baseline), faint (early or classical baseline, recedes). sensors None = no sensor, muted grey.
METHODS = {
    "CAPRA (R+C)": dict(sensors="R+C", role="ours", lw=3.0, ls="-", marker="D", filled=True),
    "CAPRA (R+C+L)": dict(sensors="R+C+L", role="ours", lw=3.0, ls="-", marker="P", filled=True),
    "GRLF (R+C)": dict(sensors="R+C", role="base", lw=1.4, ls=(0, (5, 2)), marker="D", filled=False),
    "GRLF (R+C+L)": dict(sensors="R+C+L", role="base", lw=1.4, ls=(0, (5, 2)), marker="P", filled=False),
    "GRT": dict(sensors="R", role="base", lw=1.5, ls="-", marker="o", filled=False),
    "CFAR": dict(sensors="R", role="faint", lw=1.0, ls=":", marker="x", filled=False),
    "fixed map": dict(sensors=None, role="faint", lw=1.0, ls=":", marker=None, filled=False),
    "U-Net": dict(sensors=None, role="faint", lw=1.0, ls=":", marker="h", filled=False),
    "reliability": dict(sensors=None, role="faint", lw=1.0, ls=":", marker="p", filled=False),
    "entropy-steered": dict(sensors=None, role="faint", lw=1.0, ls=":", marker="8", filled=False),
}
SINGLE = {"R": dict(marker="o"), "C": dict(marker="s"), "L": dict(marker="^")}   # a sensor alone: sensor colour, thin solid, hollow
REFERENCE = dict(alpha=0.45, ls=":")   # rule 1: L and R+C+L where LiDAR is intact are references (GT-coupled), never the headline

# -- sizes, in inches for matplotlib and in px for slides and video ----------------------------------------------------
FIGSIZE = {"slide_full": (13.0, 5.6), "slide_half": (6.4, 4.6), "poster_col": (7.0, 5.0), "bev_row": (13.0, 2.9), "bev_cell": (2.1, 2.0)}
TYPE_PX = {"title": 60, "heading": 44, "body": 30, "caption": 24, "footer": 24}   # on a 1920 x 1080 canvas; nothing under 24
VIDEO_SAFE = {"title_safe": 0.90, "action_safe": 0.93, "caption_min_px": 36, "chroma_note": "H.264 subsamples chroma: no 1-2 px coloured detail"}


def canon(key: str) -> str:
    """'C+R' -> 'R+C', 'C+L+R' -> 'R+C+L': sensors in the order R, C, L."""
    parts = {p.strip() for p in key.split("+")}
    return "+".join(s for s in "RCL" if s in parts)


def sensor_color(key: str) -> str:
    return SENSORS[canon(key)]


def ink(mode: str) -> str:
    return INK[mode]


def line_kwargs(name: str, mode: str) -> dict:
    """matplotlib keyword arguments for a method (METHODS key) or a single sensor ('R', 'C', 'L')."""
    if name in SINGLE:
        c, m = SENSORS[name], SINGLE[name]["marker"]
        return dict(color=c, lw=1.5, ls="-", marker=m, ms=4.5, mfc=SURFACE[mode], mec=c, mew=1.1)
    s = METHODS[name]
    c = SENSORS[s["sensors"]] if s["sensors"] else MUTED[mode]
    d = dict(color=c, lw=s["lw"], ls=s["ls"], alpha=0.7 if s["role"] == "faint" else 1.0)
    if s["marker"]:
        d.update(marker=s["marker"], ms=6.5 if s["role"] == "ours" else 4.5, mfc=c if s["filled"] else SURFACE[mode], mec=c, mew=1.1 if s["marker"] != "x" else 1.6)
    return d


def mix_patch(key: str, mode: str) -> dict:
    """Patch keywords for a legend swatch or a large bar: recipe stripes for a mix, solid for a single sensor.
    Two-colour recipes use facecolor + edgecolor hatch; the third colour of R+C+L is laid over with a second hatch by the caller if wanted."""
    k = canon(key)
    if k in RECIPE:
        a, b = RECIPE[k][0], RECIPE[k][1]
        return dict(facecolor=SENSORS[a], edgecolor=SENSORS[b], hatch="///", linewidth=0)
    return dict(facecolor=SENSORS[k], edgecolor="none")


def apply(mode: str = "light") -> None:
    """Set rcParams for a background. Sizes stay with the figure; colours come from the tokens.
    Grid is off by default so image axes stay clean: call ax.grid(True) on line and bar charts (it draws y lines only)."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE[mode], "axes.facecolor": SURFACE[mode], "savefig.facecolor": SURFACE[mode],
        "text.color": INK[mode], "axes.labelcolor": MUTED[mode], "axes.edgecolor": MUTED[mode],
        "xtick.color": MUTED[mode], "ytick.color": MUTED[mode], "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid.axis": "y", "grid.color": GRID[mode],
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.labelcolor": INK[mode],
        "axes.titleweight": "bold", "axes.titlesize": 11, "font.size": 10, "savefig.dpi": 150, "hatch.linewidth": 4.5,
    })


# -- checks (pure Python, no dependency): the same model as the dataviz validator ---------------------------------------
_MACHADO = {
    "protan": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216), (-0.003882, -0.048116, 1.051998)),
    "deutan": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413), (-0.011820, 0.042940, 0.968881)),
    "tritan": ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602), (0.004733, 0.691367, 0.303900)),
}


def _lin(h: str) -> tuple:
    f = lambda v: v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return tuple(f(int(h[i:i + 2], 16) / 255) for i in (1, 3, 5))


def _oklab(rgb: tuple) -> tuple:
    r, g, b = rgb
    l, m, s = (math.cbrt(v) for v in (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
                                      0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
                                      0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def delta_e(a: str, b: str, vision: str = "normal") -> float:
    """OKLab distance x 100, optionally after a Machado 2009 simulation (severity 1.0)."""
    def sim(h):
        c = _lin(h)
        if vision == "normal":
            return c
        m = _MACHADO[vision]
        return tuple(min(1.0, max(0.0, sum(m[i][j] * c[j] for j in range(3)))) for i in range(3))
    return 100 * math.dist(_oklab(sim(a)), _oklab(sim(b)))


def contrast(a: str, b: str) -> float:
    y = lambda h: 0.2126 * _lin(h)[0] + 0.7152 * _lin(h)[1] + 0.0722 * _lin(h)[2]
    hi, lo = sorted((y(a), y(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def worst_pair(colors: dict, vision: str = "normal") -> tuple:
    """(distance, name, name) of the closest two colours."""
    names = list(colors)
    return min((delta_e(colors[a], colors[b], vision), a, b) for i, a in enumerate(names) for b in names[i + 1:])


if __name__ == "__main__":
    for mode in ("light", "dark"):
        print(f"{mode}: min contrast of a sensor colour {min(contrast(c, SURFACE[mode]) for c in SENSORS.values()):.2f}"
              f", GT ink {contrast(INK[mode], SURFACE[mode]):.1f}")
    for v in ("normal", "protan", "deutan", "tritan"):
        d, a, b = worst_pair(SENSORS, v)
        print(f"worst pair, {v}: {a} / {b} {d:.1f}")
