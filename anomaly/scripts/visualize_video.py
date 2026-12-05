#!/usr/bin/env python
"""Run the whole anomaly pipeline on a video and draw every step.

    python scripts/visualize_video.py --video rec.mp4 --ckpt runs/real_hull_patchcore_r18c1/model.ckpt \
        --model patchcore --backbone resnet18 --colour green --out outputs/video_demo

Steps per sampled frame: find the brick by colour -> colour mask (+dark pixels) -> clean blob + holes -> inferred
silhouette (hull / quad) -> tight crop on grey -> centre zone -> model -> anomaly map and score.
Optionally (--mark) a synthetic black mark is painted on the held-out crops to show what a detection looks like
(the video itself has no defects unless you give it one).

Writes into --out:
    steps_*.png      step-by-step rows for chosen frames (raw, masks, silhouette, crop, zone, heatmap, marked heatmap)
    timeline.png     score over the whole video, held-out blocks, 2 s window mean, dropped frames
    filters.png      how many frames each filter dropped
    hist.png         score distributions
    gallery.png      held-out frames with the highest / lowest scores, original pixels next to the anomaly map
    annotated.mp4    the video with the brick outline, the crop and the heatmap (--video-out)
    scores.csv       per-frame scores
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import cube_crop as cc  # noqa: E402
from make_dataset import COLOURS, Detector  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(img, text, h=22, colour=(255, 255, 255)):
    bar = np.full((h, img.shape[1], 3), 35, np.uint8)
    cv2.putText(bar, text, (5, h - 6), FONT, 0.45, colour, 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def tint(img, mask, colour, a=0.6):
    o = img.copy()
    o[mask] = (o[mask] * (1 - a) + np.array(colour) * a).astype(np.uint8)
    return o


def paint_mark(crop: np.ndarray, rng: random.Random) -> np.ndarray:
    """A black marker-like patch inside the centre zone of a masked crop."""
    zone = cc.zone_for_crop(crop, 0.4)
    if zone is None or not zone.any():
        return crop
    ys, xs = np.nonzero(zone)
    j = rng.randrange(len(xs))
    cx, cy = int(xs[j]), int(ys[j])
    r = int(crop.shape[0] * rng.uniform(0.09, 0.14))
    ang = np.linspace(0, 2 * np.pi, 9, endpoint=False) + rng.uniform(0, 1)
    pts = np.array([[cx + r * rng.uniform(0.7, 1.2) * np.cos(a), cy + r * rng.uniform(0.7, 1.2) * np.sin(a)] for a in ang], np.int32)
    out = crop.copy()
    cv2.fillPoly(out, [pts], (18, 18, 18), cv2.LINE_AA)
    bg = np.all(crop == cc.FILL, axis=2)  # nothing may spill onto the grey background: restore it exactly
    out[bg] = crop[bg]
    return out


def stages(frame, det, shape, hue, tol, min_sat):
    """Every intermediate mask for one frame (for the step figure)."""
    hit = det.find(frame)
    if hit is None:
        return None
    cx, cy, area, _ = hit
    H, W = frame.shape[:2]
    half = max(int(3.0 * float(area) ** 0.5 / 2), 32)
    x0, y0, x1, y1 = max(int(cx) - half, 0), max(int(cy) - half, 0), min(int(cx) + half, W), min(int(cy) + half, H)
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hue_ok = cc.circ_dist(hsv[..., 0], hue) <= tol
    strong = hue_ok & (hsv[..., 1] >= min_sat) & (hsv[..., 2] >= 50)
    weak = hue_ok & (hsv[..., 1] >= 100) & (hsv[..., 2] >= 16) & ~strong
    raw = cc.cube_mask(frame, cx, cy, area, hue, tol, min_sat)
    if raw is None:
        return None
    sil = cc.quad_fill(raw)[0] if shape == "quad" else cc.hull_fill(raw, frame=frame)
    return dict(box=(x0, y0, x1, y1), strong=strong, weak=weak, raw=raw[y0:y1, x0:x1], sil=sil[y0:y1, x0:x1], sil_full=sil, raw_full=raw,
                centre=(cx, cy))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", choices=["padim", "patchcore"], default="patchcore")
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--colour", default="green")
    ap.add_argument("--hue-tol", type=float, default=None)
    ap.add_argument("--min-sat", type=int, default=90)
    ap.add_argument("--shape", choices=["hull", "quad"], default="hull")
    ap.add_argument("--sample-fps", type=float, default=6.0)
    ap.add_argument("--block-s", type=float, default=4.0, help="blocks used to hold out frames the model never trained on")
    ap.add_argument("--test-every", type=int, default=5, help="every Nth block was held out when the model was trained (0 = none)")
    ap.add_argument("--min-solidity", type=float, default=0.75)
    ap.add_argument("--zone-frac", type=float, default=0.3)
    ap.add_argument("--mark", action="store_true", help="also score synthetic black marks painted on held-out crops")
    ap.add_argument("--video-out", action="store_true", help="write annotated.mp4")
    ap.add_argument("--steps", type=int, default=6, help="rows in the step figures")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    crops_dir, mark_dir = out / "crops", out / "crops_marked"
    for d in (crops_dir, mark_dir):
        d.mkdir(exist_ok=True)
        for old in d.glob("*.png"):
            old.unlink()

    hue, tol = COLOURS[args.colour] if args.colour in COLOURS else (float(args.colour), 16.0)
    if args.hue_tol is not None:
        tol = args.hue_tol
    det = Detector(hue, tol, min_sat=args.min_sat)

    # ---------------------------------------------------------------- pass 1: detect, mask, crop
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / args.sample_fps))
    recs = []  # one dict per sampled frame
    idx = -1
    while True:
        if not cap.grab():
            break
        idx += 1
        if idx % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        t = idx / fps
        held = args.test_every > 0 and int(t / args.block_s) % args.test_every == args.test_every - 1
        rec = dict(idx=idx, t=t, held=held, status="ok", stem=f"f{idx:06d}_{t:07.2f}s")
        hit = det.find(frame)
        if hit is None:
            rec["status"] = "no cube"
        else:
            cx, cy, area, edge = hit
            mask = cc.cube_mask(frame, cx, cy, area, hue, tol, args.min_sat)
            if mask is None:
                rec["status"] = "no mask"
            elif edge or mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
                rec["status"] = "at edge"
            elif cc.solidity(mask) < args.min_solidity:
                rec["status"] = "ragged"
            else:
                sil = cc.quad_fill(mask)[0] if args.shape == "quad" else cc.hull_fill(mask, frame=frame)
                crop, _ = cc.tight_crop(frame, sil, 224, 0.06)
                rec.update(area=float(sil.sum()), crop=crop, centre=(cx, cy))
                cnts, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                rec["outline"] = max(cnts, key=cv2.contourArea)
        recs.append(rec)
    cap.release()
    oks = [r for r in recs if r["status"] == "ok"]
    if not oks:
        raise SystemExit("no usable frames: check --colour / --min-sat")
    med = float(np.median([r["area"] for r in oks]))
    for r in oks:
        if not 0.45 * med <= r["area"] <= 2.2 * med:
            r["status"] = "area outlier"
    oks = [r for r in recs if r["status"] == "ok"]
    print(f"{len(recs)} sampled frames, {len(oks)} usable; dropped: " +
          ", ".join(f"{k} {sum(r['status'] == k for r in recs)}" for k in ("no cube", "no mask", "at edge", "ragged", "area outlier")))

    rng = random.Random(0)
    for r in oks:
        cv2.imwrite(str(crops_dir / f"{r['stem']}.png"), r["crop"])
        if args.mark and r["held"]:
            r["marked"] = paint_mark(r["crop"], rng)
            cv2.imwrite(str(mark_dir / f"{r['stem']}.png"), r["marked"])

    # ---------------------------------------------------------------- score
    from anomalib.engine import Engine
    from anomalib.models import Padim, Patchcore
    from score import overlay, score_folder

    model = {"padim": Padim, "patchcore": Patchcore}[args.model](**({"backbone": args.backbone} if args.backbone else {}))
    engine = Engine(accelerator="cpu", logger=False, enable_progress_bar=False, default_root_dir=str(out / "_lightning"))
    by_stem = {}
    for key, folder in (("good", crops_dir), ("mark", mark_dir)):
        if key == "mark" and not any(folder.glob("*.png")):
            continue
        for row in score_folder(engine, model, Path(args.ckpt), folder, args.zone_frac):
            by_stem.setdefault(row["path"].stem, {})[key] = row
    vmax = max(float(np.max(v["map"])) for d in by_stem.values() for v in d.values() if v["map"] is not None)
    for r in oks:
        d = by_stem[r["stem"]]
        r["zone"], r["map"] = d["good"]["zone"], d["good"]["map"]
        if "mark" in d:
            r["zone_mark"], r["map_mark"] = d["mark"]["zone"], d["mark"]["map"]
    with (out / "scores.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "status", "held_out", "zone_score", "zone_score_with_mark"])
        for r in recs:
            w.writerow([f"{r['t']:.2f}", r["status"], int(r["held"]), f"{r.get('zone', ''):.4f}" if "zone" in r else "",
                        f"{r['zone_mark']:.4f}" if "zone_mark" in r else ""])

    held = [r for r in oks if r["held"]]
    gz = np.array([r["zone"] for r in held]) if held else np.array([])
    mz = np.array([r["zone_mark"] for r in held if "zone_mark" in r])
    tz = np.array([r["zone"] for r in oks if not r["held"]])
    if len(gz) and len(mz):
        au = float(((mz[:, None] > gz[None, :]).mean() + 0.5 * (mz[:, None] == gz[None, :]).mean()))
        print(f"held-out good crops {len(gz)}: median score {np.median(gz):.3f}; with painted black mark: {np.median(mz):.3f}; "
              f"AUROC good vs marked {au:.3f}")
    # ---------------------------------------------------------------- figure 1: step rows
    def pick(lst, k):
        return [lst[i] for i in np.linspace(0, len(lst) - 1, k).astype(int)] if lst else []
    pool = held or oks
    by_score = sorted(pool, key=lambda r: r["zone"])
    chosen = [by_score[0], by_score[-1]] + pick(sorted(pool, key=lambda r: r["t"]), max(args.steps - 2, 0))
    chosen = chosen[: args.steps]
    cap = cv2.VideoCapture(args.video)
    rows = []
    S = 200
    tile = lambda im, t: label(cv2.resize(im, (S, S), interpolation=cv2.INTER_NEAREST if im.shape[0] < 60 else cv2.INTER_AREA), t)  # noqa: E731
    for r in chosen:
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["idx"])
        ok, frame = cap.read()
        st = stages(frame, det, args.shape, hue, tol, args.min_sat)
        x0, y0, x1, y1 = st["box"]
        win = frame[y0:y1, x0:x1]
        full = frame.copy()
        cv2.drawContours(full, [r["outline"]], -1, (0, 255, 0), 2)
        cv2.rectangle(full, (x0, y0), (x1, y1), (0, 200, 255), 2)
        zone = cc.zone_for_crop(r["crop"], args.zone_frac)
        zov = r["crop"].copy()
        zov[~zone] = (zov[~zone] * 0.35).astype(np.uint8)
        tiles = [
            tile(full, f"1 frame @{r['t']:.1f}s, brick found"),
            tile(win, "2 search window (original)"),
            tile(tint(win, st["strong"], (0, 0, 255)), "3 colour mask (bright part)"),
            tile(tint(win, st["strong"] | st["weak"], (0, 0, 255)), "4 + dark pixels nearby"),
            tile(tint(win, st["raw"], (0, 0, 255)), "5 clean, one blob, holes filled"),
            tile(tint(win, st["sil"], (255, 120, 0)), f"6 silhouette ({args.shape})"),
            tile(r["crop"], "7 tight crop, grey background"),
            tile(zov, "8 centre zone (bright)"),
            tile(overlay(r["crop"], r["map"], vmax), f"9 anomaly map  {r['zone']:.2f}"),
        ]
        if "map_mark" in r:
            tiles.append(tile(overlay(r["marked"], r["map_mark"], vmax), f"10 + painted mark  {r['zone_mark']:.2f}"))
        rows.append(np.hstack(tiles))
    cap.release()
    w = max(x.shape[1] for x in rows)
    rows = [np.hstack([x, np.zeros((x.shape[0], w - x.shape[1], 3), np.uint8)]) for x in rows]
    for k in range(0, len(rows), 3):
        cv2.imwrite(str(out / f"steps_{k // 3 + 1}.png"), np.vstack(rows[k:k + 3]))

    # ---------------------------------------------------------------- figure 2: filters
    reasons = ["ok", "no cube", "no mask", "at edge", "ragged", "area outlier"]
    cnt = [sum(r["status"] == k for r in recs) for k in reasons]
    W, H = 900, 300
    img = np.full((H, W, 3), 255, np.uint8)
    cv2.putText(img, f"sampled frames: {len(recs)} - what each filter dropped", (10, 22), FONT, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    mx = max(cnt)
    for i, (k, c) in enumerate(zip(reasons, cnt)):
        y = 45 + i * 40
        cv2.rectangle(img, (130, y), (130 + int((W - 220) * c / mx), y + 26), (80, 170, 60) if k == "ok" else (60, 60, 210), -1)
        cv2.putText(img, k, (10, y + 19), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"{c}  ({c / len(recs):.0%})", (136 + int((W - 220) * c / mx), y + 19), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "filters.png"), img)

    # ---------------------------------------------------------------- figure 3: timeline
    W, H = 1500, 420
    img = np.full((H, W, 3), 255, np.uint8)
    T = recs[-1]["t"] + 1
    lo = min([r["zone"] for r in oks] + [r.get("zone_mark", 1) for r in oks]) - 0.02
    hi = max([r["zone"] for r in oks] + [r.get("zone_mark", 0) for r in oks]) + 0.02
    X = lambda t: int(60 + (W - 80) * t / T)  # noqa: E731
    Y = lambda v: int(H - 90 - (H - 150) * (v - lo) / (hi - lo))  # noqa: E731
    for r in recs:
        if r["held"]:
            cv2.rectangle(img, (X(r["t"] - 0.1), 40), (X(r["t"] + 0.1), H - 90), (235, 242, 255), -1)
    cv2.putText(img, "centre-zone anomaly score per frame. blue band = held-out blocks (never trained on). grey dots = frames the model trained on", (10, 20), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for v in np.linspace(lo, hi, 5):
        cv2.line(img, (60, Y(v)), (W - 20, Y(v)), (225, 225, 225), 1)
        cv2.putText(img, f"{v:.2f}", (8, Y(v) + 4), FONT, 0.4, (120, 120, 120), 1)
    for r in oks:
        cv2.circle(img, (X(r["t"]), Y(r["zone"])), 2, (0, 140, 0) if r["held"] else (170, 170, 170), -1)
        if "zone_mark" in r:
            cv2.circle(img, (X(r["t"]), Y(r["zone_mark"])), 2, (0, 0, 220), -1)
    pts = []
    for t0 in np.arange(0, T, 1.0):
        sc = [r["zone"] for r in oks if r["held"] and t0 <= r["t"] < t0 + 2.0]
        if len(sc) >= 3:
            pts.append((t0 + 1.0, float(np.mean(sc))))
    for a, b in zip(pts, pts[1:]):
        if b[0] - a[0] < 1.5:
            cv2.line(img, (X(a[0]), Y(a[1])), (X(b[0]), Y(b[1])), (0, 120, 0), 3, cv2.LINE_AA)
    cols = {"no cube": (150, 150, 150), "no mask": (150, 150, 150), "at edge": (0, 165, 255), "ragged": (200, 80, 200), "area outlier": (60, 60, 210)}
    for r in recs:
        if r["status"] in cols:
            cv2.line(img, (X(r["t"]), H - 60), (X(r["t"]), H - 40), cols[r["status"]], 2)
    cv2.putText(img, "dropped frames:", (8, H - 45), FONT, 0.4, (0, 0, 0), 1)
    x = 140
    for k, c in cols.items():
        cv2.rectangle(img, (x, H - 53), (x + 12, H - 41), c, -1)
        cv2.putText(img, k, (x + 16, H - 42), FONT, 0.4, (0, 0, 0), 1)
        x += 120
    cv2.putText(img, "green dots/line = held-out good, red dots = same crops with a painted black mark" if len(mz) else "green = held-out good", (60, H - 12), FONT, 0.5, (0, 0, 0), 1)
    for tt in range(0, int(T), 20):
        cv2.putText(img, f"{tt}s", (X(tt) - 8, H - 70), FONT, 0.4, (90, 90, 90), 1)
    cv2.imwrite(str(out / "timeline.png"), img)

    # ---------------------------------------------------------------- figure 4: histogram
    W, H = 900, 260
    img = np.full((H, W, 3), 255, np.uint8)
    bins = np.linspace(lo, hi, 31)
    sets = [("trained-on frames", tz, (170, 170, 170)), ("held-out good", gz, (60, 160, 60)), ("held-out + painted mark", mz, (60, 60, 210))]
    tops = max((np.histogram(v, bins, density=True)[0].max() for _, v, _ in sets if len(v)), default=1)
    for name, v, col in sets:
        if not len(v):
            continue
        h, _ = np.histogram(v, bins, density=True)
        for i, c in enumerate(h):
            x0 = int(40 + i * (W - 60) / 30)
            x1 = int(40 + (i + 1) * (W - 60) / 30)
            ov = img.copy()
            cv2.rectangle(ov, (x0, H - 40), (x1 - 1, H - 40 - int((H - 70) * c / tops)), col, -1)
            img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
    y = 18
    for name, v, col in sets:
        cv2.putText(img, f"{name} (n={len(v)})", (460, y), FONT, 0.5, col, 1, cv2.LINE_AA)
        y += 20
    cv2.line(img, (40, H - 40), (W - 20, H - 40), (0, 0, 0), 1)
    cv2.putText(img, "centre-zone score", (360, H - 12), FONT, 0.45, (0, 0, 0), 1)
    cv2.imwrite(str(out / "hist.png"), img)

    # ---------------------------------------------------------------- figure 5: gallery
    cap = cv2.VideoCapture(args.video)

    def zoom(r):
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["idx"])
        _, f = cap.read()
        x, y, w_, h_ = cv2.boundingRect(r["outline"])
        side = int(max(w_, h_) * 1.5)
        half = side // 2
        mx_, my_ = x + w_ // 2, y + h_ // 2
        pad = cv2.copyMakeBorder(f, half, half, half, half, cv2.BORDER_REPLICATE)
        return cv2.resize(pad[my_:my_ + side, mx_:mx_ + side], (230, 230), interpolation=cv2.INTER_AREA)

    def pairs(items, title, key="zone", mp="map", im="crop"):
        ps = []
        for r in items:
            a = zoom(r)
            b = cv2.resize(overlay(r[im], r[mp], vmax), (230, 230))
            ps.append(np.hstack([label(a, f"{r['t']:.1f}s original"), label(b, f"anomaly {r[key]:.2f}")]))
        if not ps:
            return None
        while len(ps) % 3:
            ps.append(np.zeros_like(ps[0]))
        bar = np.full((28, ps[0].shape[1] * 3, 3), 50, np.uint8)
        cv2.putText(bar, title, (8, 20), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([bar] + [np.hstack(ps[i:i + 3]) for i in range(0, len(ps), 3)])
    parts = [pairs(by_score[-6:][::-1], "held-out GOOD frames with the HIGHEST scores (false-alarm candidates)"),
             pairs(by_score[:6], "held-out GOOD frames with the LOWEST scores")]
    marked = sorted([r for r in held if "zone_mark" in r], key=lambda r: -r["zone_mark"])
    if marked:
        parts.append(pairs(marked[:3] + marked[-3:], "same crops with a PAINTED black mark: 3 highest and 3 lowest scores (synthetic)", "zone_mark", "map_mark", "marked"))
    cap.release()
    cv2.imwrite(str(out / "gallery.png"), np.vstack([p for p in parts if p is not None]))

    # ---------------------------------------------------------------- annotated video
    if args.video_out:
        cap = cv2.VideoCapture(args.video)
        vw = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.sample_fps, (1280, 420))
        tl = cv2.resize(cv2.imread(str(out / "timeline.png")), (1280, 120))
        by_idx = {r["idx"]: r for r in recs}
        for r in recs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, r["idx"])
            ok, f = cap.read()
            if not ok:
                break
            f = cv2.resize(f, (560, 315))
            sc = 560 / 1280
            if "outline" in r:
                cv2.drawContours(f, [(r["outline"].astype(np.float32) * sc).astype(np.int32)], -1, (0, 255, 0), 2)
            cv2.putText(f, f"t={r['t']:.1f}s  {r['status']}" + ("  HELD-OUT" if r["held"] else ""), (8, 24), FONT, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            row = np.zeros((300, 1280, 3), np.uint8)
            row[:, :560] = cv2.resize(f, (560, 300))
            if r["status"] == "ok":
                row[:, 580:880] = cv2.resize(r["crop"], (300, 300))
                row[:, 900:1200] = cv2.resize(overlay(r["crop"], r["map"], vmax), (300, 300))
                cv2.putText(row, f"score {r['zone']:.2f}", (905, 28), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(row, "frame skipped: " + r["status"], (600, 150), FONT, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
            t_strip = tl.copy()
            cx = int(60 / 1500 * 1280 + (1280 - 80 / 1500 * 1280) * r["t"] / T)
            cv2.line(t_strip, (cx, 0), (cx, 120), (0, 0, 0), 2)
            vw.write(np.vstack([row, t_strip]))
        vw.release()
        cap.release()
    print("written to", out)
    return recs


if __name__ == "__main__":
    main()
