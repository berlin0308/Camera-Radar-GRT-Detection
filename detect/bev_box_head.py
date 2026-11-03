"""Learned BEV -> box head on the saved polar BEV maps, trained on the OpenBox pseudo-GT (10/18; plan P1.14 item 2).

CenterNet-style: input channels (radar prob [, camera occ]) + az / range position channels on the polar grid pooled to
256 az x 256 range; a small dilated conv trunk at stride 1; per-class centre heatmap (vru, vehicle) + offset + log size
+ yaw. Trained on the two other outdoor traces of the fold (their OpenBox teachers), tested on the fold's trace.
Output: cache/det/head_<fold>_<input>/<trace>/det.npz (VoxelNeXt layout, z / h from class priors) and
results/det3d/head_<fold>_<input>.json (recall / precision at the validation-chosen score, AP@radius; clean and the
listed camera variants with clean radar, e.g. night_s3).

  IQ1M_DATA=.../data_s4 IQ1M_STRIDE=4 python detect/bev_box_head.py --fold fifth --input CR --device cuda:3
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

from detect.iq1m_lidar import DATA  # noqa: E402
from detect.run_lidar_detector import CLASSES  # noqa: E402
from eval.figures import FOV, N_AZ, N_RNG, RES, RMAX  # noqa: E402

TRACES = {"fifth": "outdoor/fifth", "central": "outdoor/shadyside.central", "west": "outdoor/shadyside.west"}
TEACHER = {"fifth": "openbox_fifth", "central": "openbox_central", "west": "openbox_west"}
GROUPS = ["vru", "vehicle"]
CLASS_ID = {"vru": CLASSES.index("pedestrian") + 1, "vehicle": CLASSES.index("car") + 1}
PRIOR_H = {"vru": 1.7, "vehicle": 1.5}
POOL = 4                      # az 1024 -> 256
NA, NR = N_AZ // POOL, N_RNG
AZ_DEG = np.linspace(-90, 90, N_AZ).reshape(NA, POOL).mean(1)   # pooled column -> azimuth (deg, BEV convention: left = -90)
RADIUS = {"vru": 1.0, "vehicle": 2.0}


def cell_xy():
    r = (np.arange(NR) + 0.5) * RES
    az = np.radians(-AZ_DEG)
    return np.stack([np.cos(az)[:, None] * r[None], np.sin(az)[:, None] * r[None]], -1)   # [NA, NR, 2]


def teacher_boxes(fold: str, cfg: str):
    """-> rows (GT row index), per row: list of (group, x, y, l, w, yaw); only inside the eval region."""
    trace = TRACES[fold]
    t = yaml.safe_load(open(REPO / cfg))
    th = np.array([t["classes"].get(c, {}).get("thresh", np.inf) for c in CLASSES])
    group = {c: g for g, cs in t["groups"].items() for c in cs}
    d = np.load(DATA / "cache/det" / TEACHER[fold] / trace / "det.npz")
    b, s, lab, fr = d["boxes"], d["scores"], d["labels"], d["frame"]
    cls = np.array(CLASSES)[lab - 1]
    az = -np.degrees(np.arctan2(b[:, 1], b[:, 0])); r = np.hypot(b[:, 0], b[:, 1])
    keep = (s >= th[lab - 1]) & (az > FOV[0]) & (az < FOV[1]) & (r < RMAX) & np.isin(cls, list(group))
    f_ts = dict(zip(d["frames"].tolist(), d["frame_ts"].tolist()))   # LiDAR frame -> timestamp (no LidarFrames: its index read is slow)
    gt_ts = np.load(DATA / "cache/lidar_bev/clean" / trace / "lidar_ts.npy")
    rows = {int(i): int(np.argmin(np.abs(gt_ts - f_ts[int(i)]))) for i in np.unique(fr[keep])}
    rows = {i: rw for i, rw in rows.items() if abs(gt_ts[rw] - f_ts[i]) < 1e-3}
    out = {}
    for k in np.flatnonzero(keep):
        rw = rows.get(int(fr[k]))
        if rw is None:
            continue
        out.setdefault(rw, []).append((group[cls[k]], float(b[k, 0]), float(b[k, 1]), float(b[k, 3]), float(b[k, 4]), float(b[k, 6])))
    return out, int(len(gt_ts)), {rw: (i, f_ts[i]) for i, rw in rows.items()}


def load_maps(trace: str, inp: str, cam_variant: str = "tc_clean", rows=None):
    """-> float16 [N, C, NA, NR] in RAM: radar prob (pooled max over az), camera occ (pooled max)."""
    prob = np.load(DATA / "cache/radar_bev/clean" / trace / "prob.npy", mmap_mode="r")
    n = len(prob) if rows is None else len(rows)
    idx = np.arange(len(prob)) if rows is None else np.asarray(rows)
    chans = [np.empty((n, NA, NR), np.float16)]
    cam = None
    if inp == "CR":
        cam = np.load(DATA / "cache/camera_bev" / cam_variant / trace / "occ.npy", mmap_mode="r")
        chans.append(np.empty((n, NA, NR), np.float16))
    for k0 in range(0, n, 512):
        ks = idx[k0:k0 + 512]
        p = np.asarray(prob[ks]).reshape(len(ks), NA, POOL, NR).max(2)
        chans[0][k0:k0 + len(ks)] = p.astype(np.float16) / 255
        if cam is not None:
            c = np.unpackbits(np.asarray(cam[ks]), axis=-1, count=N_RNG).reshape(len(ks), NA, POOL, NR).max(2)
            chans[1][k0:k0 + len(ks)] = c
    return np.stack(chans, 1)


def targets(boxes, dev):
    """per frame list of boxes -> heatmap [2, NA, NR], reg [6, NA, NR] (dAz, dR, log l, log w, sin, cos), mask [NA, NR]."""
    hm = np.zeros((2, NA, NR), np.float32); reg = np.zeros((6, NA, NR), np.float32); mask = np.zeros((NA, NR), np.float32)
    for g, x, y, l, w, yaw in boxes:
        r = np.hypot(x, y); az = -np.degrees(np.arctan2(y, x))
        fa = (az + 90) / 180 * (NA - 1); fr = r / RES - 0.5
        ia, ir = int(round(fa)), int(round(fr))
        if not (0 <= ia < NA and 0 <= ir < NR):
            continue
        ext_az = max(w, 0.6) / max(r, 1.0) / np.radians(180 / (NA - 1))   # footprint in az cells
        ext_r = max(l, 0.6) / RES
        sa, sr = max(1.0, 0.25 * ext_az), max(1.0, 0.25 * ext_r)
        wa, wr = int(3 * sa) + 1, int(3 * sr) + 1
        a0, a1, r0, r1 = max(0, ia - wa), min(NA, ia + wa + 1), max(0, ir - wr), min(NR, ir + wr + 1)
        ga = np.exp(-((np.arange(a0, a1) - fa) ** 2) / (2 * sa ** 2)); gr = np.exp(-((np.arange(r0, r1) - fr) ** 2) / (2 * sr ** 2))
        gi = GROUPS.index(g)
        hm[gi, a0:a1, r0:r1] = np.maximum(hm[gi, a0:a1, r0:r1], ga[:, None] * gr[None])
        hm[gi, ia, ir] = 1.0   # the centre cell is the positive (CenterNet); the gaussian is the penalty reduction
        reg[:, ia, ir] = [fa - ia, fr - ir, np.log(max(l, 0.2)), np.log(max(w, 0.2)), np.sin(yaw), np.cos(yaw)]
        mask[ia, ir] = 1
    return torch.from_numpy(hm), torch.from_numpy(reg), torch.from_numpy(mask)


class Head(nn.Module):
    def __init__(self, cin: int, ch: int = 64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(cin + 2, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU())
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv2d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm2d(ch), nn.ReLU(),
                                                  nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch)) for d in (1, 2, 4, 8, 1))
        self.hm = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, 2, 1))
        self.reg = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, 6, 1))
        nn.init.constant_(self.hm[-1].bias, -4.0)
        a = torch.linspace(-1, 1, NA)[:, None].expand(NA, NR); r = torch.linspace(0, 1, NR)[None].expand(NA, NR)
        self.register_buffer("pos", torch.stack([a, r])[None])

    def forward(self, x):
        x = torch.cat([x, self.pos.expand(x.shape[0], -1, -1, -1)], 1)
        x = self.stem(x)
        for b in self.blocks:
            x = F.relu(x + b(x))
        return self.hm(x), self.reg(x)


def focal(pred_logit, gt):
    p = torch.sigmoid(pred_logit).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float(); neg = 1 - pos
    lp = torch.log(p) * (1 - p) ** 2 * pos; ln = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    return -(lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


def decode(hm_logit, reg, k=60, thr=0.01):
    """-> list per frame of (group, score, x, y, l, w, yaw) via 3x3 peak NMS (vectorised: one GPU->CPU copy per batch)."""
    hm = torch.sigmoid(hm_logit)
    hm = hm * (F.max_pool2d(hm, 3, 1, 1) == hm).float()
    sc, idx = hm.flatten(1).topk(k)                      # [B, k]
    sc, idx = sc.cpu().numpy(), idx.cpu().numpy()
    g, rem = np.divmod(idx, NA * NR); ia, ir = np.divmod(rem, NR)
    rg = reg.cpu().numpy()                               # [B, 6, NA, NR]
    out = []
    for b in range(hm.shape[0]):
        m = sc[b] >= thr
        r6 = rg[b][:, ia[b][m], ir[b][m]]                # [6, n]
        fa, fr = ia[b][m] + r6[0], ir[b][m] + r6[1]
        rad = (fr + 0.5) * RES; az = np.radians(-(fa / (NA - 1) * 180 - 90))
        out.append([(GROUPS[gi], float(s), float(rad[j] * np.cos(az[j])), float(rad[j] * np.sin(az[j])), float(np.exp(r6[2, j])), float(np.exp(r6[3, j])), float(np.arctan2(r6[4, j], r6[5, j])))
                    for j, (gi, s) in enumerate(zip(g[b][m], sc[b][m]))])
    return out


def score(preds: dict, teacher: dict, thr: float):
    """preds / teacher: row -> boxes. -> recall / precision at `thr` and AP (score-ranked greedy centre matching) per group."""
    res = {}
    for g in GROUPS:
        rad = RADIUS[g]
        n_t = sum(sum(1 for b in bs if b[0] == g) for bs in teacher.values())
        ranked = sorted(((p[1], rw, p[2], p[3]) for rw, ps in preds.items() for p in ps if p[0] == g), reverse=True)
        used = {rw: np.zeros(sum(1 for b in bs if b[0] == g), bool) for rw, bs in teacher.items()}
        tpos = {rw: np.array([[b[1], b[2]] for b in bs if b[0] == g]).reshape(-1, 2) for rw, bs in teacher.items()}
        tp = np.zeros(len(ranked), bool); scores = np.array([r[0] for r in ranked])
        for k, (s, rw, x, y) in enumerate(ranked):
            t = tpos.get(rw)
            if t is None or not len(t):
                continue
            d = np.hypot(t[:, 0] - x, t[:, 1] - y); d[used[rw]] = np.inf
            j = int(d.argmin())
            if d[j] < rad:
                tp[k] = True; used[rw][j] = True
        ctp = np.cumsum(tp); rec = ctp / max(n_t, 1); prec = ctp / np.arange(1, len(tp) + 1)
        ap = 0.0
        for lv in np.linspace(0, 1, 101):   # 101-point interpolated AP
            ap += (prec[rec >= lv].max() if (rec >= lv).any() else 0.0) / 101
        m = scores >= thr
        res[g] = {"teacher": n_t, "pred": int(m.sum()), f"recall@{rad}": float(tp[m].sum() / max(n_t, 1)),
                  f"precision@{rad}": float(tp[m].sum() / max(m.sum(), 1)), f"AP@{rad}": float(ap)}
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fold", choices=list(TRACES), default="fifth")
    p.add_argument("--input", choices=["R", "CR"], default="CR")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda:3")
    p.add_argument("--test-cams", nargs="+", default=["tc_clean", "tc_night_s3"])
    p.add_argument("--config", default="configs/det_teacher_openbox.yaml")
    p.add_argument("--limit", type=int, help="smoke test: frames per training trace")
    p.add_argument("--name", default=None)
    args = p.parse_args()
    name = args.name or f"head_{args.fold}_{args.input}"
    dev = torch.device(args.device)
    torch.manual_seed(0); np.random.seed(0)
    # training data: the other two outdoor traces, last 15 % of each (by row) held out for the score threshold
    train_x, train_t, val_x, val_t = [], [], [], []
    for f in TRACES:
        if f == args.fold:
            continue
        tb, n, _ = teacher_boxes(f, args.config)
        rows = np.arange(n) if args.limit is None else np.arange(0, n, max(1, n // args.limit))
        x = load_maps(TRACES[f], args.input, rows=rows)
        cut = int(0.85 * len(rows))
        train_x.append(x[:cut]); val_x.append(x[cut:])
        train_t += [tb.get(int(r), []) for r in rows[:cut]]; val_t += [tb.get(int(r), []) for r in rows[cut:]]
        print(f"{f}: {len(rows)} frames, {sum(len(v) for v in tb.values())} teacher boxes", flush=True)
    train_x, val_x = np.concatenate(train_x), np.concatenate(val_x)
    model = Head(train_x.shape[1]).to(dev)
    print(f"device {dev} (cuda available {torch.cuda.is_available()})", flush=True)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M; train {len(train_x)} frames, val {len(val_x)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.1)
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        ks = np.random.randint(0, len(train_x), args.batch)
        x = torch.from_numpy(train_x[ks].astype(np.float32)).to(dev)
        hm, reg, mask = (torch.stack(z).to(dev) for z in zip(*(targets(train_t[k], dev) for k in ks)))
        ph, pr = model(x)
        l_hm = focal(ph, hm)
        l_reg = (F.l1_loss(pr, reg, reduction="none") * mask[:, None]).sum() / mask.sum().clamp(min=1)
        loss = l_hm + 0.5 * l_reg
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
        if step % 500 == 0 or step == 1:
            print(f"step {step} loss {loss.item():.3f} (hm {l_hm.item():.3f} reg {l_reg.item():.3f}) {time.perf_counter() - t0:.0f} s", flush=True)
    model.eval()

    def predict(x_np, bs=64):
        out, t0 = [], time.perf_counter()
        with torch.no_grad():
            for k0 in range(0, len(x_np), bs):
                x = torch.from_numpy(x_np[k0:k0 + bs].astype(np.float32)).to(dev)
                out += decode(*model(x))
        print(f"predicted {len(x_np)} frames in {time.perf_counter() - t0:.0f} s", flush=True)
        return out
    # score threshold: best F1-like (mean over groups of recall * precision) on the validation frames
    vp = predict(val_x)
    vt = {i: b for i, b in enumerate(val_t)}
    best = max(np.linspace(0.05, 0.6, 12), key=lambda t: np.mean([(lambda r: r[f"recall@{RADIUS[g]}"] * r[f"precision@{RADIUS[g]}"])(score({i: b for i, b in enumerate(vp)}, vt, t)[g]) for g in GROUPS]))
    out_dir = DATA / "results/det3d"; out_dir.mkdir(parents=True, exist_ok=True)
    rd = DATA / "results/fusion" / name; rd.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), rd / "head.pt")
    results = {"fold": args.fold, "input": args.input, "steps": args.steps, "train_frames": int(len(train_x)), "score_thr": float(best), "tests": {}}
    tb, n, row_frame = teacher_boxes(args.fold, args.config)
    rows = np.array(sorted(tb))
    for cam in (args.test_cams if args.input == "CR" else ["tc_clean"]):
        t0 = time.perf_counter(); x = load_maps(TRACES[args.fold], args.input, cam_variant=cam, rows=rows); print(f"loaded {len(rows)} test frames ({cam}) in {time.perf_counter() - t0:.0f} s", flush=True)
        preds = dict(zip(rows.tolist(), predict(x)))
        res = score(preds, {int(r): tb[int(r)] for r in rows}, best)
        results["tests"][cam] = res
        print(f"TEST {args.fold} {cam}: " + "  ".join(f"{g}: R@{RADIUS[g]} {r[f'recall@{RADIUS[g]}']:.2f} P {r[f'precision@{RADIUS[g]}']:.2f} AP {r[f'AP@{RADIUS[g]}']:.3f} (n_t {r['teacher']}, n_p {r['pred']})" for g, r in res.items()), flush=True)
        # det.npz in the teacher layout for the frames scored (clean camera only)
        if cam == "tc_clean":
            B, S, L, Fr, Ts = [], [], [], [], []
            for r, ps in preds.items():
                fi, fts = row_frame[int(r)]
                for g, s, x_, y_, l, w, yaw in ps:
                    if s < best:
                        continue
                    B.append([x_, y_, PRIOR_H[g] / 2, l, w, PRIOR_H[g], yaw, 0, 0]); S.append(s); L.append(CLASS_ID[g]); Fr.append(fi); Ts.append(fts)
            d = DATA / "cache/det" / name / TRACES[args.fold]; d.mkdir(parents=True, exist_ok=True)
            fr_sorted = sorted(row_frame[int(r)] for r in rows)
            np.savez(d / "det.npz", frames=np.array([f for f, _ in fr_sorted]), frame_ts=np.array([t for _, t in fr_sorted]),
                     boxes=np.array(B, np.float32).reshape(-1, 9), scores=np.array(S, np.float32), labels=np.array(L, np.int16), frame=np.array(Fr, np.int32), ts=np.array(Ts))
            json.dump({"model": f"BEV box head ({args.input}) trained on the OpenBox teachers of the other outdoor traces", "score": "heatmap peak score", "classes": CLASSES,
                       "lidar_height_m": json.load(open(DATA / "cache/det" / TEACHER[args.fold] / TRACES[args.fold] / "meta.json"))["lidar_height_m"]}, open(d / "meta.json", "w"), indent=2)
    json.dump(results, open(out_dir / f"{name}.json", "w"), indent=2)
    print("->", out_dir / f"{name}.json")


if __name__ == "__main__":
    # self-checks: decode inverts the target placement; score finds a perfect prediction
    hm, reg, mask = targets([("vehicle", 10.0, 2.0, 4.0, 1.8, 0.3)], "cpu")
    assert mask.sum() == 1 and hm.max() == 1
    lg = torch.full((1, 2, NA, NR), -10.0); lg[0] = torch.where(hm > 0.999, torch.tensor(10.0), torch.tensor(-10.0))
    (g, s, x, y, l, w, yaw), = decode(lg, reg[None])[0]
    assert g == "vehicle" and abs(x - 10) < 0.1 and abs(y - 2) < 0.15 and abs(l - 4) < 0.05, (x, y, l)
    r = score({0: [("vehicle", 0.9, x, y, l, w, yaw)]}, {0: [("vehicle", 10.0, 2.0, 4.0, 1.8, 0.3)]}, 0.5)
    assert r["vehicle"]["recall@2.0"] == 1.0 and r["vehicle"]["AP@2.0"] > 0.99, r
    main()
