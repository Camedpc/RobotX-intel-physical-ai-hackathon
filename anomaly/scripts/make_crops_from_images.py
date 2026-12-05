#!/usr/bin/env python
"""Cut brick-only crops (the make_dataset.py tight recipe) from folders of still frames.

    python scripts/make_crops_from_images.py --images <dir> [--prefix ep013 ep014] --colour 174 --hue-tol 5 --min-sat 150 \
        --out data/real_defect/defect

For datasets that come as PNG frames instead of videos (e.g. anomaly_images/wrist/good and .../defect).
Same steps as make_dataset.py: find the brick by colour, mask it, infer the full silhouette, tight crop on grey,
and drop frames with no brick / brick touching the frame edge / ragged mask / area outliers.
`--prefix` keeps only files whose name starts with one of the given strings (e.g. episode names).
Writes the crops (named like the source frame) and a small report; prints how many frames each filter dropped.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cube_crop import cube_mask, hull_fill, quad_fill, solidity, tight_crop  # noqa: E402
from make_dataset import COLOURS, Detector  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder of frames (png/jpg)")
    ap.add_argument("--prefix", nargs="*", default=None, help="only files starting with one of these (e.g. ep004 ep005)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--colour", default="red", help="name or OpenCV hue 0-179")
    ap.add_argument("--hue-tol", type=float, default=None)
    ap.add_argument("--min-sat", type=int, default=90)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--margin", type=float, default=0.06)
    ap.add_argument("--min-solidity", type=float, default=0.75)
    ap.add_argument("--min-area", type=float, default=0.45)
    ap.add_argument("--max-area", type=float, default=2.2)
    ap.add_argument("--keep-edge", action="store_true")
    ap.add_argument("--shape", choices=["hull", "quad"], default="hull", help="silhouette: convex hull (default) or enclosing quadrilateral (pale bricks)")
    ap.add_argument("--no-pale", action="store_true", help="hull mode: keep pale pixels in hull corners (cream / white bricks)")
    ap.add_argument("--no-hull", action="store_true")
    args = ap.parse_args(argv)

    if args.colour in COLOURS:
        hue, tol = COLOURS[args.colour]
    else:
        hue, tol = float(args.colour), 16.0
    if args.hue_tol is not None:
        tol = args.hue_tol
    det = Detector(hue, tol, min_sat=args.min_sat)

    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if args.prefix:
        files = [p for p in files if any(p.name.startswith(x) for x in args.prefix)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()

    stats = {"frames": len(files), "no_cube": 0, "no_mask": 0, "at_edge": 0, "ragged": 0, "area_outlier": 0, "kept": 0}
    cands = []
    for p in files:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        hit = det.find(frame)
        if hit is None:
            stats["no_cube"] += 1
            continue
        cx, cy, area, edge = hit
        if edge and not args.keep_edge:
            stats["at_edge"] += 1
            continue
        mask = cube_mask(frame, cx, cy, area, hue, tol, args.min_sat)
        if mask is None:
            stats["no_mask"] += 1
            continue
        if not args.keep_edge and (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()):
            stats["at_edge"] += 1
            continue
        if args.min_solidity > 0 and solidity(mask) < args.min_solidity:
            stats["ragged"] += 1
            continue
        if args.shape == "quad":
            mask, _ = quad_fill(mask)
        elif not args.no_hull:
            mask = hull_fill(mask, frame=None if args.no_pale else frame)
        crop, _ = tight_crop(frame, mask, args.size, args.margin)
        cands.append((p, float(mask.sum()), crop))
    if cands:
        med = statistics.median(a for _, a, _ in cands)
        for p, a, crop in cands:
            if args.min_area * med <= a <= args.max_area * med:
                cv2.imwrite(str(out / f"{p.stem}.png"), crop)
                stats["kept"] += 1
            else:
                stats["area_outlier"] += 1
    print(f"{args.images} {args.prefix or ''}: {stats}")
    return stats


if __name__ == "__main__":
    main()
