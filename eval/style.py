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
# the recipe of a mix, for stripes in legends and large areas (see mix_patches)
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
HATCH_WIDTH = 2.0   # pt, recipe stripes
REFERENCE = dict(alpha=0.45, ls=":")   # rule 1: L and R+C+L where LiDAR is intact are references (GT-coupled), never the headline

def canon(key: str) -> str:
    """'C+R' -> 'R+C', 'C+L+R' -> 'R+C+L': sensors in the order R, C, L."""
    parts = {p.strip() for p in key.split("+")}
    return "+".join(s for s in "RCL" if s in parts)


def sensor_color(key: str) -> str:
    k = canon(key)
    if k not in SENSORS:
        raise KeyError(f"no colour token for {key!r} (sensors R, C, L; mixes R+C, C+L, R+C+L): draw it muted and say so in the caption")
    return SENSORS[k]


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


def mix_patches(key: str, mode: str) -> list:
    """Patch keyword dicts to lay over the same rectangle, in order: recipe stripes for a mix (one colour per sensor), a solid fill for a single sensor.
    R+C: radar fill + camera stripes. R+C+L: radar fill + camera stripes one way + LiDAR stripes the other way.
    Use for legends, bars and large areas; lines and small cells stay solid (sensor_color)."""
    k = canon(key)
    if k not in RECIPE:
        return [dict(facecolor=sensor_color(k), edgecolor="none")]
    first, *rest = RECIPE[k]
    out = [dict(facecolor=SENSORS[first], edgecolor=SENSORS[rest[0]], hatch="///", linewidth=0, hatch_linewidth=HATCH_WIDTH)]
    for sensor in rest[1:]:
        out.append(dict(facecolor="none", edgecolor=SENSORS[sensor], hatch="\\\\", linewidth=0, hatch_linewidth=HATCH_WIDTH))
    return out


BEV_AZ, BEV_RES_M = 1024, 0.08737720774357578   # the scoreboard grid (scoreboard.defs N_AZ, RES); tests/test_style.py checks they agree


def stripe_period_m(axis_px: float, span_m: float = 41.0, period_px: float = 12.0) -> float:
    """Metres per stripe period that draws `period_px` pixels on an axis `axis_px` wide showing `span_m` metres (the fan is about 41 m wide)."""
    return period_px * span_m / axis_px


def bev_colours(mask, key: str, mode: str = "light", period_m: float = 1.0, angle_deg: float = 45.0):
    """Cells of a BEV mask [1024 az, 256 range] in the colours of the sensors that made it: solid for one sensor, recipe stripes for a mix.

    Returns x, y in metres (x right, y forward, as the fan plots) and a hex colour per cell. Stripes run at `angle_deg` in metric space with
    period `period_m`, one band per sensor of the recipe: R+C alternates radar and camera, R+C+L cycles radar, camera, LiDAR.
    A cell is striped only if it lies at least half a period inside its region (distance to the region's edge on a 0.1 m raster):
    a region narrower than one period, such as a wall seen edge-on, stays solid, and a thick region keeps a solid rim in the mix colour,
    so the mix hue stays readable and stripes appear only on the large areas where they carry the recipe.
    The grid is the scoreboard's (BEV_AZ columns over +-90 degrees, BEV_RES_M range bins).
    """
    import numpy as np
    from scipy import ndimage
    az, rg = np.nonzero(mask)
    theta = np.linspace(-np.pi / 2, np.pi / 2, mask.shape[0])[az]
    r = rg * BEV_RES_M
    x, y = np.sin(theta) * r, np.cos(theta) * r
    k = canon(key)
    colours = np.full(len(az), SENSORS[k], dtype=object)
    if k in RECIPE and len(az):
        res = 0.1
        ix, iy = np.round((x + 30) / res).astype(int), np.round(y / res).astype(int)
        raster = np.zeros((int(60 / res) + 1, int(30 / res) + 1), bool)
        raster[ix, iy] = True
        raster = ndimage.binary_closing(raster, structure=np.ones((3, 3)))
        inside = ndimage.distance_transform_edt(raster)[ix, iy] * res >= period_m / 2
        bands = [SENSORS[c] for c in RECIPE[k]]
        a = np.radians(angle_deg)
        idx = np.floor((x * np.cos(a) + y * np.sin(a)) / (period_m / len(bands))).astype(int) % len(bands)
        colours[inside] = np.array(bands, dtype=object)[idx[inside]]
    return x, y, colours


def apply(mode: str = "light") -> None:
    """Set the colour-related rcParams for a background (surface, ink, grid, spines, legend). Fonts, sizes, dpi and hatch width are not touched.
    Grid is off by default so image axes stay clean: call ax.grid(True) on line and bar charts (it draws y lines only)."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE[mode], "axes.facecolor": SURFACE[mode], "savefig.facecolor": SURFACE[mode],
        "text.color": INK[mode], "axes.labelcolor": MUTED[mode], "axes.edgecolor": MUTED[mode],
        "xtick.color": MUTED[mode], "ytick.color": MUTED[mode], "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid.axis": "y", "grid.color": GRID[mode],
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.labelcolor": INK[mode],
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
