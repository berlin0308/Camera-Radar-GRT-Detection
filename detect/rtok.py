"""R-tok: a box head on GRT's frozen occ2d decoder tokens, with its controls (docs/designs/r-tok.md; det-v1 Amendment 3).

Kinds (same recipe, rows, labels and scorer for all three):
  rtok     TokHead on the 512 x 64 x 16 token map
  rlogits  the same TokHead after GRT's frozen unpatch, i.e. on the occupancy logits `Wt + b` as a 256-channel map (control a)
  rmap     detect/bev_box_head.py::Head on the probability map pooled x4 over azimuth, 256 x 256 (control b)
The no-sensor prior (control c) is detect/prior_detector.py's, scored here on the same rows.

Training rows, selection rows and targets follow Amendment 3: the label rows of the other development locations outside each trace's
validation window (minus a gap), selection on the fold's validation-window label rows, ignore regions masked out of the heatmap loss.
Only the development traces are read (fusion.dev_split.refuse_final).

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 python detect/rtok.py train --kind rtok --fold fifth --seed 0 --labels frozen --device cuda:1
  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 python detect/rtok.py score --fold fifth --seed 0 --labels frozen --device cuda:1
  python detect/rtok.py train --kind rtok --fold fifth --smoke        # a few hundred steps on provisional labels; never a result
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from detect.bev_box_head import GROUPS, NA, NR, POOL, Head, cell_xy, decode, targets  # noqa: E402
from eval import det_score as S  # noqa: E402
from iq1m_paths import DATA  # noqa: E402

KINDS = ("rtok", "rlogits", "rmap")
FOLD_TRACES = {"fifth": ["outdoor/fifth"], "central": ["outdoor/shadyside.central"], "ptbreeze": ["bike/ptbreeze.back", "bike/ptbreeze.out"]}
STEPS, BATCH, LR = 8000, 32, 1e-3                # item 11, as detect/head_v3.py
TOK_DIR = DATA / "cache/grt_tokens/occ2d_small"
OUT = DATA / "results/det_v1/rtok"
NPA, NPR = 64, 16                                # decoder token grid: azimuth patches x range patches (token index = a * 16 + r)
SA, SR = NA // NPA, NR // NPR                    # sub-cells per patch: 4 pooled azimuth columns x 16 range bins
_MM: dict = {}


# ---------------------------------------------------------------- model

def depth_to_space(y: torch.Tensor, c: int) -> torch.Tensor:
    """[B, c * 64, 64, 16] (channel = ((k * 4) + sa) * 16 + sr) -> [B, c, 256, 256]: pooled azimuth column = a * 4 + sa, range bin = r * 16 + sr."""
    b = y.shape[0]
    return y.view(b, c, SA, SR, NPA, NPR).permute(0, 1, 4, 2, 5, 3).reshape(b, c, NA, NR)


class TokHead(nn.Module):
    """Trunk on the 64 x 16 patch grid, outputs placed on Head's 256 x 256 grid: heatmap [B, 2, 256, 256], regression [B, 6, 256, 256]."""

    def __init__(self, cin: int, ch: int = 128, unpatch: tuple | None = None):
        super().__init__()
        self.pre = None
        if unpatch is not None:                  # control (a): frozen 1 x 1 conv with GRT's unpatch (512 -> 256 logits)
            w, b = unpatch
            self.register_buffer("pre_w", w.float()[:, :, None, None].clone())
            self.register_buffer("pre_b", b.float().clone())
            self.pre = True
            cin = w.shape[0]
        self.stem = nn.Sequential(nn.Conv2d(cin + 2, ch, 1), nn.BatchNorm2d(ch), nn.ReLU())
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv2d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm2d(ch), nn.ReLU(),
                                                  nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch)) for d in (1, 2, 4, 1))
        self.hm = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, 2 * SA * SR, 1))
        self.reg = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, 6 * SA * SR, 1))
        nn.init.constant_(self.hm[-1].bias, -4.0)
        # the 1 x 1 outputs know nothing across patch edges: a depthwise 3 x 3 on the 256 x 256 outputs (identity at init) lets neighbours agree
        self.hm_s, self.reg_s = (nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False) for c in (2, 6))
        for conv in (self.hm_s, self.reg_s):
            nn.init.zeros_(conv.weight)
            conv.weight.data[:, 0, 1, 1] = 1.0
        a = torch.linspace(-1, 1, NPA)[:, None].expand(NPA, NPR)
        r = torch.linspace(0, 1, NPR)[None].expand(NPA, NPR)
        self.register_buffer("pos", torch.stack([a, r])[None])

    def forward(self, x):
        if self.pre:
            x = F.conv2d(x, self.pre_w, self.pre_b)
        x = self.stem(torch.cat([x, self.pos.expand(x.shape[0], -1, -1, -1)], 1))
        for b in self.blocks:
            x = F.relu(x + b(x))
        return self.hm_s(depth_to_space(self.hm(x), 2)), self.reg_s(depth_to_space(self.reg(x), 6))


def unpatch() -> tuple:
    sd = torch.load(TOK_DIR / "unpatch_state.pt", map_location="cpu")
    return sd["linear.weight"].float(), sd["linear.bias"].float()          # [256, 512], [256]


def build(kind: str, dev: str):
    assert kind in KINDS, kind
    if kind == "rmap":
        return Head(1).to(dev)
    return TokHead(512, unpatch=unpatch() if kind == "rlogits" else None).to(dev)


def focal_masked(pred_logit: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """detect.bev_box_head.focal with ignore regions: `valid` (1 = counts, 0 = ignored) multiplies the negative term only."""
    p = torch.sigmoid(pred_logit).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    lp = torch.log(p) * (1 - p) ** 2 * pos
    ln = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * (1 - pos)
    if valid is not None:
        ln = ln * valid
    return -(lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


# ---------------------------------------------------------------- labels, rows

def counted_boxes(truths: list) -> list:
    """Heatmap positives: counted boxes of any range inside the region, (group, x, y, l, w, yaw)."""
    return [(t.group, t.x, t.y, t.l, t.w, t.yaw) for t in truths if t.kind == "counted" and S.in_region(t.x, t.y)]


def ignore_valid(truths: list, xy: np.ndarray | None = None) -> np.ndarray:
    """[2, NA, NR] float32, 0 where an ignore region of that class absorbs a detection (distance < the class matching radius, as the scorer). Positives are never masked."""
    xy = cell_xy() if xy is None else xy
    rad, v = S.radii(), np.ones((len(GROUPS), NA, NR), np.float32)
    for t in truths:
        if t.kind != "ignore":
            continue
        dx, dy = xy[..., 0] - t.x, xy[..., 1] - t.y
        if S.CFG["match"][t.group]["distance"] == "centre":       # as the scorer's distance: VRU centre to centre, vehicle centre to footprint
            d = np.hypot(dx, dy)
        else:
            c, s = math.cos(t.yaw), math.sin(t.yaw)
            u, w = dx * c + dy * s, -dx * s + dy * c
            d = np.hypot(np.maximum(np.abs(u) - t.l / 2, 0), np.maximum(np.abs(w) - t.w / 2, 0))
        v[GROUPS.index(t.group)][d < rad[t.group]] = 0
    return v


def split_rows(rows: np.ndarray, lts: np.ndarray, window: tuple, gap_s: float) -> list:
    """Training rows of one trace: label rows before the validation window's first row by more than gap_s seconds (the window is the
    last part of the trace, so nothing follows it)."""
    lo, hi = window
    t_lo = lts[lo]
    return [int(r) for r in rows if int(r) < lo and lts[int(r)] < t_lo - gap_s]


def fold_rows(fold: str, gap_s: float | None = None) -> dict:
    """-> {"train": [(trace, row)], "val": [(trace, row)], "test": [(trace, row)]} for a fold (Amendment 3). train: the other locations' label
    rows before the validation window minus the gap; val: the fold's v3.1 validation shard rows that carry labels (selection); test: the fold's label rows."""
    from detect.gt_candidates import guard, label_rows_with_teacher, val_label_rows
    from detect.prior_detector import val_shard_rows
    gap = S.CFG["head_training"]["gap_before_validation_s"] if gap_s is None else gap_s
    other = [t for f, ts in FOLD_TRACES.items() if f != fold for t in ts]
    shards = val_shard_rows(fold)
    out = {"train": [], "val": [], "test": []}
    for t in other:
        guard(t)
        lts = np.load(DATA / "cache/lidar_bev/clean" / t / "lidar_ts.npy")
        rows = label_rows_with_teacher(t)[0]
        lo, hi = min(shards[t]), max(shards[t])
        out["train"] += [(t, r) for r in split_rows(rows, lts, (lo, hi), gap)]
        labelled = {int(r) for r in rows} | {int(r) for r in val_label_rows(t)[0]}      # the rows det-v1 labels (test grid + decision (a))
        out["val"] += [(t, r) for r in sorted(shards[t]) if r in labelled]
    for t in FOLD_TRACES[fold]:
        guard(t)
        out["test"] += [(t, int(r)) for r in label_rows_with_teacher(t)[0]]
    return out


def check_alignment(rows: dict) -> None:
    """Token rows are the rows of the radar caches: same timestamps on every trace used, and every training, selection and test row exists."""
    for t in sorted({t for rs in rows.values() for t, _ in rs}):
        ts_t = np.load(TOK_DIR / "clean" / t / "ts.npy")
        ts_p = np.load(DATA / "cache/radar_bev/clean" / t / "ts.npy")
        assert ts_t.shape == ts_p.shape and np.array_equal(ts_t, ts_p), f"{t}: token rows are not the radar rows"
        top = max(r for rs in rows.values() for tt, r in rs if tt == t)
        assert top < len(ts_t), f"{t}: row {top} is beyond the token cache ({len(ts_t)} rows)"
    t = sorted({t for rs in rows.values() for t, _ in rs})[0]          # the logits control: sigmoid(Wt + b) in GRT's patch layout = the stored probability
    w, b = unpatch()
    r = len(np.load(TOK_DIR / "clean" / t / "ts.npy")) // 2
    q = torch.sigmoid(torch.from_numpy(tok_row(t, r).astype(np.float32)).permute(1, 2, 0).reshape(-1, 512) @ w.T + b).numpy()      # [1024 tokens, 256]
    full = q.reshape(NPA, NPR, 16, 16).transpose(0, 2, 1, 3).reshape(NA * POOL, NR)           # token a*16+r, logit caz*16+crng -> az a*16+caz, range r*16+crng
    diff = np.abs(full * 255 - np.load(DATA / "cache/radar_bev/clean" / t / "prob.npy", mmap_mode="r")[r].astype(np.float32)).max()
    assert diff < 3, f"{t} row {r}: sigmoid(Wt + b) differs from the stored probability by {diff:.1f} levels"


def labels(kind: str, fold_rows_: dict, scoring: str = "S0") -> dict:
    """{(trace, row): [Truth]} for every row of a fold. 'frozen' = det-gt-v1-dev; 'provisional' = working labels (smoke runs only)."""
    from detect import gt_build as GB
    if kind == "frozen":
        t = GB.truth("det-gt-v1-dev", scoring)
        missing = [k for rs in fold_rows_.values() for k in rs if k not in t]
        assert not missing, f"{len(missing)} rows without frozen labels, e.g. {missing[:3]}"
        return t
    assert kind == "provisional", kind
    rows: dict = {}
    for rs in fold_rows_.values():
        for t, r in rs:
            rows.setdefault(t, set()).add(r)
    return GB.truth_from_records(GB.provisional_records("ignore"), scoring, {t: sorted(r) for t, r in rows.items()})


# ---------------------------------------------------------------- inputs

def tok_row(trace: str, row: int) -> np.ndarray:
    """fp16 [512, 64, 16] token map of one clean row."""
    from detect.gt_candidates import guard
    if trace not in _MM:
        _MM[trace] = np.load(TOK_DIR / "clean" / guard(trace) / "tokens.npy", mmap_mode="r")
    return np.ascontiguousarray(np.asarray(_MM[trace][row]).reshape(NPA, NPR, 512).transpose(2, 0, 1))


def rmap_row(trace: str, row: int) -> np.ndarray:
    """uint8 [256, 256]: GRT's clean probability, max over 4 azimuth columns (detect/head_v3.py's R input)."""
    key = ("p", trace)
    if key not in _MM:
        from detect.gt_candidates import guard
        _MM[key] = np.load(DATA / "cache/radar_bev/clean" / guard(trace) / "prob.npy", mmap_mode="r")
    return np.asarray(_MM[key][row]).reshape(NA, POOL, NR).max(1)


def row_input(kind: str, trace: str, row: int) -> np.ndarray:
    return rmap_row(trace, row) if kind == "rmap" else tok_row(trace, row)


def to_input(kind: str, x: torch.Tensor, dev: str) -> torch.Tensor:
    x = x.to(dev).float()
    return x[:, None] / 255 if kind == "rmap" else x


class RowSet(Dataset):
    def __init__(self, kind: str, items: list, truth: dict, draws: np.ndarray):
        self.kind, self.items, self.draws = kind, items, draws
        self.boxes = [counted_boxes(truth[k]) for k in items]
        self.ign = [[t for t in truth[k] if t.kind == "ignore"] for k in items]
        self.xy = cell_xy()

    def __len__(self):
        return len(self.draws)

    def __getitem__(self, j):
        k = int(self.draws[j])
        hm, reg, mask = targets(self.boxes[k], "cpu")
        t, r = self.items[k]
        return torch.from_numpy(row_input(self.kind, t, r)), hm, reg, mask, torch.from_numpy(ignore_valid(self.ign[k], self.xy))


# ---------------------------------------------------------------- training, inference

@torch.no_grad()
def held_out_loss(model: nn.Module, kind: str, items: list, truth: dict, dev: str, n: int = 256) -> float:
    """Diagnostic only (never used to stop or tune): the training loss on up to n selection rows."""
    items = items[:: max(1, len(items) // n)][:n]
    model.eval()
    tot, cnt = 0.0, 0
    for x, hm, reg, mask, valid in DataLoader(RowSet(kind, items, truth, np.arange(len(items))), batch_size=32, num_workers=0):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ph, pr = model(to_input(kind, x, dev))
        hm, reg, mask, valid = hm.to(dev), reg.to(dev), mask.to(dev), valid.to(dev)
        tot += float(focal_masked(ph.float(), hm, valid) + 0.5 * (F.l1_loss(pr.float(), reg, reduction="none") * mask[:, None]).sum() / mask.sum().clamp(min=1)) * len(x)
        cnt += len(x)
    model.train()
    return tot / max(cnt, 1)


def train(kind: str, items: list, truth: dict, seed: int, out: Path, dev: str, steps: int = STEPS, workers: int = 4, val_items: list | None = None) -> nn.Module:
    torch.manual_seed(seed)
    draws = np.random.default_rng(seed).integers(len(items), size=steps * BATCH)
    loader = DataLoader(RowSet(kind, items, truth, draws), batch_size=BATCH, shuffle=False, drop_last=True, num_workers=workers,
                        persistent_workers=workers > 0)
    model = build(kind, dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1)
    t0, log = time.perf_counter(), open(out / "head_log.jsonl", "w")
    for step, (x, hm, reg, mask, valid) in enumerate(loader, 1):
        x, hm, reg, mask, valid = to_input(kind, x, dev), hm.to(dev), reg.to(dev), mask.to(dev), valid.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ph, pr = model(x)
        ph, pr = ph.float(), pr.float()
        loss = focal_masked(ph, hm, valid) + 0.5 * (F.l1_loss(pr, reg, reduction="none") * mask[:, None]).sum() / mask.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1 or step == steps:
            rec = {"step": step, "loss": float(loss.detach()), "s": round(time.perf_counter() - t0)}
            if val_items and step % 2000 == 0:
                rec["held_out_loss"] = held_out_loss(model, kind, val_items, truth, dev)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"{kind} step {step} loss {loss.item():.3f} {time.perf_counter() - t0:.0f} s", flush=True)
        if step >= steps:
            break
    torch.save(model.state_dict(), out / "head.pt")
    return model.eval()


@torch.no_grad()
def infer(model: nn.Module, kind: str, items: list, dev: str, bs: int = 64) -> list:
    """Decoded boxes (group, score, x, y, l, w, yaw; 3 x 3 peaks, score >= 0.01) for every (trace, row), in order."""
    out = []
    for k0 in range(0, len(items), bs):
        x = to_input(kind, torch.from_numpy(np.stack([row_input(kind, t, r) for t, r in items[k0:k0 + bs]])), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hm, reg = model(x)
        out += decode(hm.float(), reg.float())
    return out


def series(dets: dict, truth: dict, keys: list, blocks: dict, nb: int, nms_r: dict) -> dict:
    from detect.b2_coupling import series as _series
    return _series(dets, truth, keys, blocks, nb, nms_r)


def select_nms(dets: dict, truth: dict, keys: list, blocks: dict, nb: int) -> dict:
    """Per class, the NMS radius of S.CFG['nms_grid'] with the highest validation AP (ties: the smaller radius)."""
    sel = {}
    for g in S.GROUPS:
        best = max(((series(dets, truth, keys, blocks, nb, {h: (rad if h == g else 0.0) for h in S.GROUPS})[g].value(), rad)
                    for rad in S.CFG["nms_grid"][g]), key=lambda x: (x[0], -x[1]))
        sel[g] = {"nms": best[1], "val_ap": best[0]}
    return sel


# ---------------------------------------------------------------- commands

def run_name(kind: str, fold: str, seed: int, smoke: bool) -> str:
    return f"rtok_{kind}_{fold}_s{seed}" + ("_smoke" if smoke else "")


def check_budget(what: str) -> None:
    """Wait while the shared cgroup's anonymous memory is above 40 GB (an Eng job was OOM-killed on 11/09)."""
    p = Path("/sys/fs/cgroup/memory.stat")
    while p.exists():
        anon = next(int(l.split()[1]) for l in p.read_text().splitlines() if l.startswith("anon "))
        if anon < 40 * 2 ** 30:
            return
        print(f"{what}: waiting, cgroup anon {anon / 2 ** 30:.1f} GB > 40 GB", flush=True)
        time.sleep(60)


def cmd_train(a) -> None:
    if a.labels == "provisional":
        assert a.smoke, "provisional labels train smoke runs only; a result waits for det-gt-v1-dev"
    check_budget("train")
    out = OUT / run_name(a.kind, a.fold, a.seed, a.smoke)
    out.mkdir(parents=True, exist_ok=True)
    fr = fold_rows(a.fold)
    if a.smoke:
        fr = {k: v[::max(1, len(v) // 400)] for k, v in fr.items()}
    check_alignment(fr)
    truth = labels(a.labels, fr)
    steps = a.steps or (60 if a.smoke else STEPS)
    t0 = time.perf_counter()
    model = build(a.kind, a.device)
    if (out / "head.pt").exists():
        model.load_state_dict(torch.load(out / "head.pt", map_location=a.device))
        model.eval()
    else:
        model = train(a.kind, fr["train"], truth, a.seed, out, a.device, steps, a.workers, [k for k in fr["val"] if k in truth])
    train_s = time.perf_counter() - t0
    from eval.det_rescore import frame_blocks
    keys = [k for k in fr["val"] if k in truth]
    blocks = frame_blocks(keys, sorted({t for t, _ in keys}))
    nb = max(blocks.values()) + 1
    dets = dict(zip(keys, infer(model, a.kind, keys, a.device)))
    sel = select_nms(dets, truth, keys, blocks, nb)
    json.dump({"kind": a.kind, "fold": a.fold, "seed": a.seed, "labels": a.labels, "steps": steps, "train_rows": len(fr["train"]),
               "val_rows": len(keys), "selection": sel, "train_seconds": round(train_s), "provisional": a.labels != "frozen"},
              open(out / "selection.json", "w"), indent=1)
    print(json.dumps(sel), f"GPU_SECONDS {train_s:.0f}", flush=True)


def prior_counts(train_keys: list, truth: dict) -> np.ndarray:
    """[2, NA, NR] counts of the training rows' counted label centres per cell of the head grid (detect/prior_detector.counts, on these labels)."""
    from eval.figures import RES
    c = np.zeros((len(GROUPS), NA, NR))
    for k in train_keys:
        for g, x, y, *_ in counted_boxes(truth[k]):
            ia = int(np.clip((S.az_deg(x, y) + 90) / 180 * NA * POOL, 0, NA * POOL - 1)) // POOL
            ir = int(np.clip(math.hypot(x, y) / RES, 0, NR - 1))
            c[GROUPS.index(g), ia, ir] += 1
    return c


def prior_series(fr: dict, truth0: dict, truth: dict, keys: list, blocks: dict, nb: int) -> tuple:
    """Control (c): the no-sensor prior from the same training labels, K per class chosen on the same selection rows; same detections on every row."""
    from detect.prior_detector import detections, select_k
    from eval.det_rescore import frame_blocks
    c = prior_counts(fr["train"], truth0)
    vkeys = [k for k in fr["val"] if k in truth0]
    vblocks = frame_blocks(vkeys, sorted({t for t, _ in vkeys}))
    k = select_k(c, vkeys, truth0, vblocks, max(vblocks.values()) + 1)
    d = detections(c, k)
    return series({key: d for key in keys}, truth, keys, blocks, nb, {g: 0.0 for g in S.GROUPS}), k


def cmd_score(a) -> None:
    from eval.det_rescore import frame_blocks
    name = lambda k: OUT / run_name(k, a.fold, a.seed, a.smoke)  # noqa: E731
    fr = fold_rows(a.fold)
    if a.smoke:
        fr = {k: v[::max(1, len(v) // 400)] for k, v in fr.items()}
    check_alignment(fr)
    truths = {sc: labels(a.labels, fr, sc) for sc in S.CFG["scorings"]}
    keys = [k for k in fr["test"] if k in truths["S0"]]
    blocks = frame_blocks(keys, FOLD_TRACES[a.fold])
    nb = max(blocks.values()) + 1
    W = S.boot_weights(nb)
    dets, nms = {}, {}
    for kind in KINDS:
        model = build(kind, a.device)
        model.load_state_dict(torch.load(name(kind) / "head.pt", map_location=a.device))
        model.eval()
        nms[kind] = {g: json.load(open(name(kind) / "selection.json"))["selection"][g]["nms"] for g in S.GROUPS}
        dets[kind] = dict(zip(keys, infer(model, kind, keys, a.device)))
    rep = {"fold": a.fold, "seed": a.seed, "labels": a.labels, "provisional": a.labels != "frozen", "frames": len(keys), "blocks": nb, "scorings": {}}
    for sc, truth in truths.items():
        ser, res = {}, {}
        for kind in KINDS:
            s = series(dets[kind], truth, keys, blocks, nb, nms[kind])
            for g in S.GROUPS:
                ser[(kind, g)] = s[g]
                res[f"{kind}/{g}"] = {"ap": s[g].value(), "ci": S.ci(np.array([s[g].value(w) for w in W])), "nms": nms[kind][g]}
        p, k_prior = prior_series(fr, truths["S0"], truth, keys, blocks, nb)
        for g in S.GROUPS:
            ser[("prior", g)] = p[g]
            res[f"prior/{g}"] = {"ap": p[g].value(), "ci": S.ci(np.array([p[g].value(w) for w in W])), "k": k_prior[g]}
        paired = {}
        for g in S.GROUPS:
            for x, y in (("rtok", "rmap"), ("rtok", "rlogits"), ("rlogits", "rmap"), ("rtok", "prior"), ("rlogits", "prior"), ("rmap", "prior")):
                paired[f"{x} - {y} / {g}"] = S.paired(ser[(x, g)], ser[(y, g)], W)
        rep["scorings"][sc] = {"ap_near": res, "paired": paired}
    out = OUT / f"rtok_report_{a.fold}_s{a.seed}{'_smoke' if a.smoke else ''}.json"
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps({k: {"diff": round(v["diff"], 3), "ci": [round(c, 3) for c in v["ci"]]} for k, v in rep["scorings"]["S0"]["paired"].items()}, indent=1))
    print("->", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["train", "score"])
    ap.add_argument("--kind", choices=KINDS)
    ap.add_argument("--fold", choices=list(FOLD_TRACES), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", choices=["frozen", "provisional"], default="frozen")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.labels = "provisional"
    if a.cmd == "train":
        assert a.kind, "--kind"
    {"train": cmd_train, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
