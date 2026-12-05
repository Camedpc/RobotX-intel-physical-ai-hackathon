#!/usr/bin/env python
"""Make FAKE defective crops from held-out good crops, so the pipeline can be tested before real defects exist.

Each good crop gets one random synthetic flaw:
    dot     a dark marker-like dot
    glare   a soft white highlight (what un-fused specular glare looks like)
    bite    a chunk missing (replaced by the table colour)
    stain   a patch of the wrong colour (red / orange / blue)
    scratch a thin bright line across the brick

These are only a smoke test. Real defects from the kickoff will look different; replace
data/<name>/defect/ with real photos as soon as you have them.

    python scripts/make_fake_defects.py --data data/green_cube
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from cube_crop import FILL, mask_from_crop, zone_from_mask  # noqa: E402

KINDS = ("dot", "glare", "bite", "stain", "scratch")


def add_defect(img: np.ndarray, kind: str, rng: random.Random, scale: float = 1.0) -> np.ndarray:
    h, w = img.shape[:2]
    out = img.copy()
    mask = mask_from_crop(img)  # tight crop with grey background -> flaws only inside the brick, near its centre
    if mask is not None:
        ys, xs = np.nonzero(zone_from_mask(mask, 0.4))
        j = rng.randrange(len(xs))
        cx, cy = int(xs[j]), int(ys[j])
        r = int(np.sqrt(mask.sum()) * rng.uniform(0.07, 0.13))
    else:
        # old loose crops: flaws land near the centre, where the brick is
        cx = int(w * rng.uniform(0.35, 0.65))
        cy = int(h * rng.uniform(0.35, 0.65))
        r = int(min(h, w) * rng.uniform(0.07, 0.13))
    r = max(int(r * scale), 4)  # scale > 1: bigger, more visible marks
    if kind == "dot":
        marker = rng.choice([(20, 20, 20), (150, 40, 20), (30, 30, 170)])  # black, blue, red pen (BGR)
        cv2.circle(out, (cx, cy), max(3, r // 2), marker, -1, cv2.LINE_AA)
    elif kind == "glare":
        layer = np.zeros((h, w), np.float32)
        cv2.circle(layer, (cx, cy), r * 2, 1.0, -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), r * 0.8)[..., None]
        out = (out * (1 - layer) + 255 * layer).astype(np.uint8)
    elif kind == "bite":
        # a hole shows what is behind the brick: the light table (not the grey fill, which would be read as background)
        bg = (225, 225, 225) if mask is not None else np.median(
            np.concatenate([img[:6].reshape(-1, 3), img[-6:].reshape(-1, 3)]), axis=0)
        cv2.circle(out, (cx, cy), r, tuple(int(v) for v in bg), -1, cv2.LINE_AA)
    elif kind == "stain":
        colour = rng.choice([(40, 40, 200), (30, 120, 230), (200, 80, 30)])  # red, orange, blue (BGR)
        layer = np.zeros((h, w), np.float32)
        cv2.ellipse(layer, (cx, cy), (r * 2, r), rng.uniform(0, 180), 0, 360, 1.0, -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), 2)[..., None] * 0.85
        out = (out * (1 - layer) + np.array(colour, np.float32) * layer).astype(np.uint8)
    elif kind == "scratch":
        a = rng.uniform(0, np.pi)
        dx, dy = int(np.cos(a) * r * 2.5), int(np.sin(a) * r * 2.5)
        cv2.line(out, (cx - dx, cy - dy), (cx + dx, cy + dy), (235, 235, 235), 2, cv2.LINE_AA)
    if mask is not None:
        out[~mask] = FILL  # nothing may spill onto the grey background
    return out


def generate(data: Path, seed: int = 0, per_image: int = 1, scale: float = 1.0, name: str = "defect") -> int:
    rng = random.Random(seed)
    src = sorted((data / "test_good").glob("*.png"))
    if not src:
        raise SystemExit(f"no crops in {data / 'test_good'} - run make_dataset.py first")
    dst = data / name
    dst.mkdir(exist_ok=True)
    for old in dst.glob("fake_*.png"):
        old.unlink()
    n = 0
    for p in src:
        img = cv2.imread(str(p))
        for k in range(per_image):
            kind = KINDS[n % len(KINDS)]
            cv2.imwrite(str(dst / f"fake_{kind}_{p.stem}_{k}.png"), add_defect(img, kind, rng, scale))
            n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/green_cube")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0, help="size of the flaws relative to the default (2-3 = big, very visible marks)")
    ap.add_argument("--name", default="defect", help="output folder inside --data (default defect)")
    args = ap.parse_args()
    print(f"wrote {generate(Path(args.data), args.seed, 1, args.scale, args.name)} fake defects -> {Path(args.data) / args.name}")
