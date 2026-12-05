#!/usr/bin/env python
"""Turn a video of a cube into an Anomalib `Folder` dataset (good crops only).

    python scripts/make_dataset.py --video my_cube.mp4 --colour green --out data/green_cube

What it does
    1. finds the cube in every Nth frame by colour (or takes its position from a perception recording),
    2. cuts a square crop around it, the same way every time (see `crop_square`),
    3. drops bad frames: cube missing / half hidden / touching the frame edge / blurred / near-duplicate,
    4. splits the video into blocks of --block-s seconds and holds out every --test-every'th block,
    5. writes the dataset, a manifest.json (what was done, with which settings) and a preview.jpg.

Output
    <out>/good/         training crops (normal only)
    <out>/test_good/    held-out normal crops, for checking false alarms
    <out>/manifest.json settings + counts per video
    <out>/preview.jpg   contact sheet of random training crops - LOOK AT IT before training
    (<out>/defect/ is yours: put real defective crops there; train.py can also make fake ones)

Colour: --colour {red,orange,yellow,green,blue,purple,pink} | auto | a number (OpenCV hue 0-179)
        `auto` picks the most common saturated hue in the video - check the printed value.
One cube in view works best. With several objects of the same colour (or bowls) restrict the search with
        --roi, or use the perception tracker below, which keeps an id per cube.
Perception recordings: if --tracks is given (or <name>_tracks.jsonl sits next to <name>_raw.mp4 and --key is set)
        the cube's position comes from the tracker instead of colour; use it when several cubes are in view.

Why whole blocks and not random frames: neighbouring frames are nearly identical, so a random split leaks
training images into the test set. Blocks are interleaved (not "last 20%") so every pose appears in both parts.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cube_crop import cube_mask, estimate_hue, hull_fill, quad_fill, solidity, tight_crop  # noqa: E402

# OpenCV hue is 0-179. (hue, tolerance); red wraps around 0 and is handled in `colour_mask`.
COLOURS = {
    "red": (0, 10),
    "orange": (14, 8),
    "yellow": (28, 10),
    "green": (70, 22),
    "blue": (108, 14),
    "purple": (140, 14),
    "pink": (165, 12),
}


# --------------------------------------------------------------------------------------------
# crop recipe - import this at inference time so training and inference see identical crops
# --------------------------------------------------------------------------------------------
def crop_square(frame: np.ndarray, cx: float, cy: float, area: float, pad: float = 2.2, size: int = 224) -> np.ndarray:
    """Square crop centred on the cube; side = pad * sqrt(blob area) (>= 48 px), resized to size x size.

    The frame is edge-padded first, so a cube near the border still gets the same framing.
    """
    half = max(int(pad * float(area) ** 0.5 / 2), 24)
    padded = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_REPLICATE)
    x, y = int(round(cx)) + half, int(round(cy)) + half
    crop = padded[y - half : y + half, x - half : x + half]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------------------------
# colour detection
# --------------------------------------------------------------------------------------------
@dataclass
class Detector:
    hue: float
    tol: float
    min_sat: int = 90
    min_val: int = 50
    min_area_frac: float = 0.0004  # of the frame; below this the blob is noise
    detect_width: int = 640  # frames are shrunk to this width for detection (speed); results are scaled back
    roi: tuple[float, float, float, float] | None = None  # (x0, y0, x1, y1) as fractions of the frame; search only here

    def mask(self, hsv: np.ndarray) -> np.ndarray:
        h = hsv[..., 0].astype(np.int16)
        d = np.abs(h - int(round(self.hue)))
        d = np.minimum(d, 180 - d)  # circular distance, so red works on both sides of 0
        m = (d <= self.tol) & (hsv[..., 1] >= self.min_sat) & (hsv[..., 2] >= self.min_val)
        return m.astype(np.uint8) * 255

    def find(self, frame: np.ndarray) -> tuple[float, float, float, bool] | None:
        """Largest blob of the colour -> (cx, cy, area, touches_border) in full-frame pixels, or None."""
        H, W = frame.shape[:2]
        ox = oy = 0
        if self.roi:
            ox, oy = int(self.roi[0] * W), int(self.roi[1] * H)
            frame = frame[oy : int(self.roi[3] * H), ox : int(self.roi[2] * W)]
            if frame.size == 0:
                return None
        W = frame.shape[1]
        s = min(1.0, self.detect_width / W)
        small = cv2.resize(frame, (int(W * s), int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
        m = self.mask(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
        k = max(3, int(min(small.shape[:2]) * 0.008) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
        n, _, stats, cents = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = stats[i]
        if area < self.min_area_frac * small.shape[0] * small.shape[1]:
            return None
        edge = x <= 1 or y <= 1 or x + w >= small.shape[1] - 1 or y + h >= small.shape[0] - 1
        return cents[i][0] / s + ox, cents[i][1] / s + oy, float(area) / (s * s), bool(edge)


def auto_hue(video: Path, samples: int = 40, min_sat: int = 120, min_val: int = 60) -> float:
    """Most common saturated hue over evenly spread frames of the video (a white table has none)."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hist = np.zeros(180)
    for idx in np.linspace(0, max(total - 1, 0), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if not ok:
            continue
        f = cv2.resize(f, (320, int(f.shape[0] * 320 / f.shape[1])))
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        sel = (hsv[..., 1] >= min_sat) & (hsv[..., 2] >= min_val)
        hist += np.bincount(hsv[..., 0][sel].ravel(), minlength=180)
    cap.release()
    if hist.sum() == 0:
        raise SystemExit("--colour auto found no saturated pixels; pass --colour <name|hue> explicitly")
    smooth = np.convolve(np.r_[hist[-6:], hist, hist[:6]], np.ones(13), "same")[6:-6]
    return float(np.argmax(smooth))


def resolve_colour(spec: str, video: Path) -> tuple[float, float]:
    if spec in COLOURS:
        return COLOURS[spec]
    if spec == "auto":
        h = auto_hue(video)
        print(f"  auto colour: hue {h:.0f} (OpenCV 0-179). Wrong? pass --colour <name> or --colour {h:.0f} --hue-tol N")
        return h, 16.0
    try:
        return float(spec), 16.0
    except ValueError:
        raise SystemExit(f"unknown colour '{spec}': use {', '.join(COLOURS)}, auto, or a hue number 0-179")


# --------------------------------------------------------------------------------------------
# candidate frames
# --------------------------------------------------------------------------------------------
@dataclass
class Candidate:
    t: float
    cx: float
    cy: float
    area: float
    crop: np.ndarray
    sharp: float


def sharpness(crop: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def read_tracks(path: Path, key: str) -> dict[int, tuple[float, float, float, float | None]]:
    """video time in ms -> (cx, cy, area, hue), for updates where the tracker truly sees `key` (not a prediction)."""
    out: dict[int, tuple[float, float, float, float | None]] = {}
    with path.open() as f:
        for line in f:
            d = json.loads(line)
            for t in d["tracks"]:
                if t["key"] == key and t["seen"] and t["state"] == "visible":
                    out[round(d["video_t"] * 1000)] = (t["c"][0], t["c"][1], t["area"], t.get("hue"))
    return out


def collect(video: Path, det: Detector | None, tracks: dict | None, args) -> tuple[list[Candidate], dict]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / args.sample_fps))
    frame_px = cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    stats = {"frames": n_frames, "fps": round(fps, 2), "frame_px": int(frame_px), "looked_at": 0, "no_cube": 0, "no_mask": 0, "ragged": 0, "at_edge": 0}

    # the tracker may run slower than the video (e.g. every 2nd frame): match the nearest update within 1 frame
    track_by_frame = {round(t_ms / 1000 * fps): v for t_ms, v in tracks.items()} if tracks is not None else None
    cands: list[Candidate] = []
    idx = -1
    while True:
        ok = cap.grab()
        if not ok:
            break
        idx += 1
        if idx % step:
            continue
        near = None
        if track_by_frame is not None:
            near = next((j for j in (idx, idx - 1, idx + 1) if j in track_by_frame), None)
            if near is None:
                stats["no_cube"] += 1
                continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        stats["looked_at"] += 1
        hue = tol = min_sat = None
        if track_by_frame is not None:
            cx, cy, area, hue = track_by_frame[near]
            tol, min_sat = (args.hue_tol if args.hue_tol is not None else 14.0), args.min_sat
        else:
            hit = det.find(frame)
            if hit is None:
                stats["no_cube"] += 1
                continue
            cx, cy, area, edge = hit
            if edge and not args.keep_edge:
                stats["at_edge"] += 1
                continue
            hue, tol, min_sat = det.hue, det.tol, det.min_sat
        if args.crop == "tight":
            if hue is None:  # tracks file without colour: read it off the frame at the tracked position
                hue = estimate_hue(frame, cx, cy, area, min_sat or 90)
                if hue is None:
                    stats["no_mask"] += 1
                    continue
            mask = cube_mask(frame, cx, cy, area, hue, tol, min_sat)
            if mask is None:
                stats["no_mask"] += 1
                continue
            if not args.keep_edge and (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()):
                stats["at_edge"] += 1
                continue
            if args.min_solidity > 0 and solidity(mask) < args.min_solidity:
                stats["ragged"] += 1  # mask eaten into by a glove / deep shadow: the crop would be misleading
                continue
            if args.shape == "quad":
                mask, _ = quad_fill(mask)  # parallelogram prior: restores corners / edges missed on pale bricks
            elif not args.no_hull:
                mask = hull_fill(mask, frame=None if args.no_pale else frame)  # the brick's shape is known: include its dark interior / missed pixels
            crop, _ = tight_crop(frame, mask, args.size, args.margin)
            area = float(mask.sum())  # real brick area: a gripper covering part of it shows up as an area outlier
        else:
            crop = crop_square(frame, cx, cy, area, args.pad, args.size)
        cands.append(Candidate(idx / fps, cx, cy, area, crop, sharpness(crop)))
    cap.release()
    return cands, stats


def filter_candidates(cands: list[Candidate], args) -> tuple[list[Candidate], dict]:
    """Drop area outliers (half hidden / merged), blurred frames and near-duplicates."""
    rej = {"area_outlier": 0, "blurred": 0, "duplicate": 0}
    if not cands:
        return cands, rej
    med_area = statistics.median(c.area for c in cands)
    keep = [c for c in cands if args.min_area * med_area <= c.area <= args.max_area * med_area]
    rej["area_outlier"] = len(cands) - len(keep)

    if keep and args.min_sharp > 0:
        med_sharp = statistics.median(c.sharp for c in keep)
        sharp = [c for c in keep if c.sharp >= args.min_sharp * med_sharp]
        rej["blurred"] = len(keep) - len(sharp)
        keep = sharp

    if args.min_diff > 0:
        out: list[Candidate] = []
        last = None
        for c in keep:
            small = cv2.resize(cv2.cvtColor(c.crop, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
            if last is not None and float(np.abs(small - last).mean()) < args.min_diff:
                rej["duplicate"] += 1
                continue
            out.append(c)
            last = small
        keep = out

    if args.max_images and len(keep) > args.max_images:
        sel = np.linspace(0, len(keep) - 1, args.max_images).astype(int)
        keep = [keep[i] for i in sel]
    return keep, rej


def sanity_warnings(cands: list[Candidate], stats: dict, tracks_mode: bool) -> list[str]:
    """Hints that the detector probably locked on to something that is not the cube (a bowl, the table...)."""
    out = []
    if not cands:
        return out
    frac = statistics.median(c.area for c in cands) / max(stats["frame_px"], 1)
    if frac > 0.04:
        out.append(f"the detected blob covers {frac:.0%} of the frame - that is not a small cube (a bowl or the table?). "
                   "Pass --colour <name> and/or --roi, or use the perception tracker (--key).")
    seen = len(cands) + stats["at_edge"]
    if not tracks_mode and seen and stats["at_edge"] / seen > 0.3:
        out.append(f"the blob touches the frame edge in {stats['at_edge'] / seen:.0%} of frames - probably a bowl or the table, not the cube.")
    return out


def contact_sheet(paths: list[Path], cols: int = 8, tile: int = 112, rows: int = 4, seed: int = 0) -> np.ndarray | None:
    if not paths:
        return None
    rng = np.random.default_rng(seed)
    pick = [paths[i] for i in sorted(rng.choice(len(paths), size=min(len(paths), cols * rows), replace=False))]
    tiles = [cv2.resize(cv2.imread(str(p)), (tile, tile)) for p in pick]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])


# --------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", nargs="+", required=True, help="one or more videos of the cube (any format OpenCV reads)")
    ap.add_argument("--out", default="data/cube", help="dataset folder to write (default data/cube)")
    ap.add_argument("--colour", default="auto", help="cube colour: name | auto | hue 0-179 (default auto)")
    ap.add_argument("--hue-tol", type=float, default=None, help="override the hue tolerance of --colour")
    ap.add_argument("--min-sat", type=int, default=90, help="min saturation (0-255) of cube pixels; raise if the table is picked up")
    ap.add_argument("--roi", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"), default=None,
                    help="search for the cube only in this part of the frame, as fractions 0-1 (e.g. 0.2 0.3 0.8 1.0)")
    ap.add_argument("--tracks", nargs="*", default=None, help="perception <rec>_tracks.jsonl per video (needs --key)")
    ap.add_argument("--key", default=None, help="perception track id to follow, e.g. cube:1 (enables tracks mode)")
    ap.add_argument("--size", type=int, default=224, help="crop side in px (default 224)")
    ap.add_argument("--crop", choices=["tight", "loose"], default="tight",
                    help="tight: crop around the brick only, everything else painted grey (default). "
                         "loose: the old square of --pad x sqrt(blob area) with the background left in")
    ap.add_argument("--margin", type=float, default=0.06, help="tight crop: extra border around the brick, fraction of its size (default 0.06)")
    ap.add_argument("--min-solidity", type=float, default=0.75,
                    help="tight crop: drop frames whose raw colour mask is less convex than this (brick mostly lost in shadow; 0=off)")
    ap.add_argument("--shape", choices=["hull", "quad"], default="hull",
                    help="tight crop silhouette: convex hull of the colour mask (default) or an enclosing quadrilateral "
                         "(the brick is about a parallelogram; better for pale bricks such as cream; falls back to the hull "
                         "when the outline is not quad-like)")
    ap.add_argument("--no-pale", action="store_true",
                    help="hull mode: do not drop pale unsaturated pixels from hull corners (needed for cream / white bricks)")
    ap.add_argument("--no-hull", action="store_true",
                    help="tight crop: do not infer the brick silhouette as the convex hull of the colour mask")
    ap.add_argument("--pad", type=float, default=2.2, help="loose crop: side = pad * sqrt(cube blob area) (default 2.2)")
    ap.add_argument("--sample-fps", type=float, default=6.0, help="frames looked at per second of video (default 6)")
    ap.add_argument("--min-area", type=float, default=0.45, help="drop blobs smaller than this x the median area: half-hidden cube (default 0.45)")
    ap.add_argument("--max-area", type=float, default=2.2, help="drop blobs bigger than this x the median area: merged with something (default 2.2)")
    ap.add_argument("--min-sharp", type=float, default=0.3, help="drop crops sharper than this fraction of the median (blur filter, 0=off)")
    ap.add_argument("--min-diff", type=float, default=4.0, help="skip a crop if it differs from the last kept one by less than this (0=off)")
    ap.add_argument("--max-images", type=int, default=600, help="cap on kept crops per video, spread evenly (0=no cap)")
    ap.add_argument("--keep-edge", action="store_true", help="keep detections touching the frame border (usually cut off)")
    ap.add_argument("--block-s", type=float, default=4.0, help="seconds per split block (default 4)")
    ap.add_argument("--split", choices=["block", "video"], default="block",
                    help="held-out set = every Nth time block of each video (block, default) or every Nth whole video (video; use with many episodes)")
    ap.add_argument("--test-every", type=int, default=5, help="every Nth block is held out; 0 = no held-out set (default 5 = 20%%)")
    ap.add_argument("--append", action="store_true", help="keep crops already in --out instead of replacing them")
    args = ap.parse_args(argv)

    videos = [Path(v) for v in args.video]
    for v in videos:
        if not v.exists():
            raise SystemExit(f"missing {v}")
    tracks_files: list[Path | None] = [None] * len(videos)
    if args.key:
        given = [Path(t) for t in args.tracks] if args.tracks else []
        for i, v in enumerate(videos):
            guess = Path(str(v).replace("_raw.mp4", "_tracks.jsonl"))
            tracks_files[i] = given[i] if i < len(given) else (guess if guess != v and guess.exists() else None)
            if tracks_files[i] is None or not tracks_files[i].exists():
                raise SystemExit(f"--key needs a tracks file for {v}: pass --tracks <file> (or name the video <rec>_raw.mp4)")

    out = Path(args.out)
    for sub in ("good", "test_good"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        if not args.append:
            for old in (out / sub).glob("*.png"):
                old.unlink()

    manifest = {"settings": {k: v for k, v in vars(args).items() if k != "video"}, "videos": []}
    total = {"good": 0, "test_good": 0}
    for vi, (v, tf) in enumerate(zip(videos, tracks_files)):
        print(f"\n{v.name}")
        det, tracks = None, None
        if tf is not None:
            tracks = read_tracks(tf, args.key)
            print(f"  tracks mode: {len(tracks)} updates where {args.key} is visible")
        else:
            hue, tol = resolve_colour(args.colour, v)
            det = Detector(hue, args.hue_tol if args.hue_tol is not None else tol, min_sat=args.min_sat,
                           roi=tuple(args.roi) if args.roi else None)
        cands, stats = collect(v, det, tracks, args)
        kept, rej = filter_candidates(cands, args)
        warn = sanity_warnings(cands, stats, tracks is not None)
        if not kept:
            raise SystemExit(
                f"no usable crops from {v.name} ({stats}). Cube colour wrong or too small? Try --colour <name>, "
                "--min-sat 60, or check the video." + "".join(f"\n  hint: {w}" for w in warn)
            )
        counts = {"good": 0, "test_good": 0}
        for c in kept:
            if args.split == "video":  # whole videos (episodes) are held out: no pose / scene leaks between train and test
                held = args.test_every > 0 and vi % args.test_every == args.test_every - 1
            else:
                held = args.test_every > 0 and int(c.t / args.block_s) % args.test_every == args.test_every - 1
            split = "test_good" if held else "good"
            cv2.imwrite(str(out / split / f"{v.stem}_{c.t:07.2f}s.png"), c.crop)
            counts[split] += 1
        for k in total:
            total[k] += counts[k]
        info = {"video": str(v), "tracks": str(tf) if tf else None, **stats, "rejected": rej, "kept": counts,
                "warnings": warn}
        if det:
            info["hue"], info["hue_tol"] = det.hue, det.tol
        manifest["videos"].append(info)
        print(f"  looked at {stats['looked_at']} frames: no cube {stats['no_cube']}, no mask {stats['no_mask']}, ragged {stats['ragged']}, at edge {stats['at_edge']}, "
              f"area outliers {rej['area_outlier']}, blurred {rej['blurred']}, duplicates {rej['duplicate']}")
        print(f"  kept {counts['good']} train + {counts['test_good']} held-out crops")
        for w in warn:
            print(f"  WARNING: {w}")

    manifest["totals"] = total
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    sheet = contact_sheet(sorted((out / "good").glob("*.png")))
    if sheet is not None:
        cv2.imwrite(str(out / "preview.jpg"), sheet)

    print(f"\ndataset: {out}   good/ {len(list((out / 'good').glob('*.png')))}   "
          f"test_good/ {len(list((out / 'test_good').glob('*.png')))}")
    print(f"LOOK AT {out / 'preview.jpg'}: " + ("only the brick should be visible, on grey, with no gripper or hand pixels."
          if args.crop == "tight" else "the cube should be centred and fill about half of each crop."))
    if total["good"] < 100:
        print(f"warning: only {total['good']} training crops; PaDiM/PatchCore want ~100+ covering every pose you will meet.")
    if total["test_good"] == 0 and args.test_every > 0:
        print("warning: nothing held out (video shorter than the block length?). Lower --block-s.")
    return manifest


if __name__ == "__main__":
    main()
