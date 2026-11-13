"""Parsers for the merged result docs the catch-up deck reads. Every table number in the deck comes through here, never typed.

Sources (all on master):
  docs/v4-trackA-results.md   per-fold Chamfer/F tables, CE/mCE, C2 rows, MetaBEV secondary, seed check, by-condition means,
                              paired Chamfer and F@0.5 differences, metric agreement
  docs/results/v4-realworld-report.md   real-world means (Chamfer and F@0.5) per window
  docs/results/v4-realworld-f05-report.md   real-world paired differences and agreement
"""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TA = REPO / "docs/v4-trackA-results.md"
RW = REPO / "docs/results/v4-realworld-report.md"
RWF = REPO / "docs/results/v4-realworld-f05-report.md"
FOLDS = ("fifth", "central", "ptbreeze")
CONDS = ("night", "rain", "snow", "smoke", "mud")
SEV = ("s1", "s2", "s3", "s4")
ROWS21 = ["clean"] + [f"{c}_{s}" for c in CONDS for s in SEV]
COLS4 = ("C", "R-GRT", "C+R-CFAR", "C+R-GRT")


def _lines():
    return TA.read_text().splitlines()


def _table(lines, start):
    """Rows (list of cell strings) of the first markdown table after line index `start`."""
    i = start
    while i < len(lines) and not lines[i].startswith("|"):
        i += 1
    rows = []
    while i < len(lines) and lines[i].startswith("|"):
        rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
        i += 1
    return rows[2:]  # drop header and separator


def _find(lines, pat, after=0):
    for i in range(after, len(lines)):
        if re.match(pat, lines[i]):
            return i
    raise KeyError(pat)


def fold_chamfer_f():
    """fold -> {'cd': {row: {col: float}}, 'f': {row: {col: float}}}: the two tables under '### Chamfer' of each fold section."""
    L = _lines()
    out = {}
    for f in FOLDS:
        i0 = _find(L, rf"## Fold {f}")
        j = _find(L, r"### Chamfer", i0)
        t1 = _table(L, j)
        # second table starts after the first one ends
        k = j
        while not L[k].startswith("|"):
            k += 1
        while L[k].startswith("|"):
            k += 1
        t2 = _table(L, k)
        out[f] = {"cd": {r[0]: dict(zip(COLS4, map(float, r[1:5]))) for r in t1},
                  "f": {r[0]: dict(zip(COLS4, map(float, r[1:5]))) for r in t2}}
    return out


def fold_mce():
    """fold -> {column label: {'mce': float, 'worst': str}} from the CE/mCE table of each fold."""
    L = _lines()
    out = {}
    for f in FOLDS:
        i0 = _find(L, rf"## Fold {f}")
        j = _find(L, r"### CE, mCE", i0)
        d = {}
        for r in _table(L, j):
            d[r[0]] = {"mce": float(r[6]), "mrr": float(r[7]), "worst": r[8]}
        out[f] = d
    return out


def c2_rows():
    """fold -> row -> (no_worse: bool, ci_tolerant: bool, c2grt, rgrt, c)."""
    L = _lines()
    out = {}
    for f in FOLDS:
        i0 = _find(L, rf"## Fold {f}")
        j = _find(L, r"### C2 rows", i0)
        d = {}
        for r in _table(L, j):
            d[r[0]] = (r[5].strip().lower() == "yes", r[6].strip().lower() == "yes", float(r[1]), float(r[2]), float(r[3]))
        out[f] = d
    return out


def verdicts():
    """The three pre-registered verdict rows as strings, by claim."""
    L = _lines()
    j = _find(L, r"## Verdicts")
    return {r[0]: r[1:] for r in _table(L, j)}


def metabev():
    L = _lines()
    j = _find(L, r"## Pre-registered secondary")
    return {r[0]: r[1:] for r in _table(L, j)}


def seed_check():
    L = _lines()
    j = _find(L, r"## Seed check")
    return [r for r in _table(L, j)]


def mean_table():
    """row -> {col: (value, lo, hi)} for the 'Mean over the folds' table; cols C+R-GRT, C+R-CFAR, C, MetaBEV."""
    L = _lines()
    j = _find(L, r"### Mean over the folds")
    out = {}
    for r in _table(L, j):
        d = {}
        for name, cell in zip(("C+R-GRT", "C+R-CFAR", "C", "MetaBEV"), r[1:5]):
            m = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", cell)
            d[name] = tuple(map(float, m.groups())) if m else None
        out[r[0]] = d
    return out


def _paired(section_pat):
    L = _lines()
    j = _find(L, section_pat)
    out = {}
    for r in _table(L, j):
        d = {}
        for name, cell in zip(FOLDS + ("mean",), r[1:5]):
            m = re.match(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\](\*?)", cell)
            v, lo, hi = float(m.group(1)), float(m.group(2)), float(m.group(3))
            d[name] = (v, lo, hi, bool(m.group(4)))
        out[r[0]] = d
    return out


def paired_cd():
    return _paired(r"## Paired difference: C\+R-GRT minus")


def paired_f():
    return _paired(r"## Paired difference in F@0\.5")


def agreement():
    """row -> {fold/mean: (category, favoured)}; category in agree|disagree|Chamfer only|F only|neither."""
    L = _lines()
    j = _find(L, r"### Metric agreement")
    out = {}
    for r in _table(L, j):
        d = {}
        for name, cell in zip(FOLDS + ("mean",), r[1:5]):
            m = re.match(r"(agree|disagree|Chamfer only|F only|neither)(?: \(([^)]*)\))?", cell)
            d[name] = (m.group(1), m.group(2))
        out[r[0]] = d
    return out


def real_means(window_set="primary"):
    """window -> (column, row) -> (cd, lo, hi, f, flo, fhi) from the real-world report."""
    L = RW.read_text().splitlines()
    out, win, on = {}, None, False
    for ln in L:
        if ln.startswith("# Window set:"):
            on = ln.split(":")[1].strip() == window_set
            continue
        if not on:
            continue
        m = re.match(r"## (day|dusk|night): (\d+) frames, (\d+) blocks", ln)
        if m:
            win = m.group(1)
            out[win] = {"frames": int(m.group(2)), "blocks": int(m.group(3)), "v": {}}
            continue
        if win and ln.startswith("| ") and not ln.startswith("| column") and not ln.startswith("|---"):
            c = [x.strip() for x in ln.strip("|").split("|")]
            a = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", c[2])
            b = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", c[3])
            out[win]["v"][(c[0], c[1])] = tuple(map(float, a.groups())) + tuple(map(float, b.groups()))
    return out


def real_pairs(window_set="primary"):
    """list of (statistic, condition, cd text, f text, agreement) from the F@0.5 report."""
    L = RWF.read_text().splitlines()
    out, on = [], False
    for ln in L:
        if ln.startswith("## Window set:"):
            on = ln.split(":")[1].strip() == window_set
            continue
        if on and ln.startswith("| ") and not ln.startswith("| statistic") and not ln.startswith("|---"):
            out.append([x.strip() for x in ln.strip("|").split("|")])
    return out


def agreement_counts_trackA():
    ag = agreement()
    fold_cells = {}
    mean_cells = {}
    for r, d in ag.items():
        for k, (cat, _) in d.items():
            tgt = mean_cells if k == "mean" else fold_cells
            tgt[cat] = tgt.get(cat, 0) + 1
    return fold_cells, mean_cells


if __name__ == "__main__":
    fc, mc = agreement_counts_trackA()
    print("fold cells", fc, "mean cells", mc)
    c2 = c2_rows()
    for f in FOLDS:
        print(f, "C2 yes", sum(v[0] for v in c2[f].values()), "ci-tol", sum(v[1] for v in c2[f].values()))
    pc = paired_cd()
    n = sum(1 for r in pc.values() for f in FOLDS if r[f][3])
    print("excluding 0:", n, "of", len(pc) * 3, "mean-cells", sum(1 for r in pc.values() if r["mean"][3]), "of", len(pc))
    print("non-excluding:", [(r, f) for r, d in pc.items() for f in FOLDS if not d[f][3]])
    print(real_means()["night"]["v"][("sbev_grt", "clean")])
    print(len(real_pairs()), len(real_pairs("sensitivity")))


def sensor_failure():
    """fold -> column label -> {'cam': 'cd / f', 'rad': ..., 'clean': ...} from the '### Sensor failure' table of each fold."""
    L = _lines()
    out = {}
    for f in FOLDS:
        i0 = _find(L, rf"## Fold {f}")
        j = _find(L, r"### Sensor failure", i0)
        out[f] = {r[0]: {"cam": r[1], "rad": r[2], "clean": r[3]} for r in _table(L, j)}
    return out


def motion_table():
    """(fold, cell) -> (boxes, unknown share text) from docs/v4-amend-progress.md section 1."""
    out = {}
    for ln in (REPO / "docs/v4-amend-progress.md").read_text().splitlines():
        m = re.match(r"\| (fifth|central|ptbreeze) \| (vru|vehicle) (near|far) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) % \|", ln)
        if m:
            out[(m.group(1), f"{m.group(2)} {m.group(3)}")] = (int(m.group(4)), int(m.group(8)))
    return out
