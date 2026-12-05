#!/usr/bin/env python
"""Score images with a trained checkpoint: anomaly score, good/defective label, heatmap overlay.

    python scripts/score.py --ckpt runs/green_cube_padim/model.ckpt --model padim \
        --images data/green_cube/test_good data/green_cube/defect

Every folder given to --images is scored and summarised on its own line, so folder names act as the
"ground truth" (put good crops in one folder and defective ones in another). One crop file works too.
Heatmap overlays go to <out>/<folder name>/ (red = where the model thinks it is wrong).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from anomalib.engine import Engine  # noqa: E402
from anomalib.models import Padim, Patchcore  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from cube_crop import zone_for_crop, zone_score  # noqa: E402

MODELS = {"padim": Padim, "patchcore": Patchcore}


def score_folder(engine: Engine, model, ckpt: Path, folder: Path, zone_frac: float = 0.3) -> list[dict]:
    """Return one dict per image: path, score (whole image), zone (centre-zone score), label, anomaly map (H x W).

    `zone` is the highest anomaly-map value inside the centre of the brick (see cube_crop.zone_for_crop); for old
    loose crops without a grey background it equals `score`'s map maximum over the whole image.
    """
    batches = engine.predict(model=model, ckpt_path=ckpt, data_path=folder)
    rows = []
    for b in batches or []:
        scores = b.pred_score.flatten().tolist()
        labels = b.pred_label.flatten().tolist()
        for i, path in enumerate(b.image_path):
            amap = b.anomaly_map[i].squeeze().cpu().numpy() if b.anomaly_map is not None else None
            zone = None
            if amap is not None and zone_frac > 0:
                img = cv2.imread(str(path))
                zone = zone_for_crop(img, zone_frac) if img is not None else None
            rows.append({"path": Path(path), "score": scores[i], "label": bool(labels[i]), "map": amap,
                         "zone": zone_score(amap, zone) if amap is not None else scores[i]})
    return rows


def overlay(img_bgr: np.ndarray, amap: np.ndarray, vmax: float) -> np.ndarray:
    heat = np.clip(amap / max(vmax, 1e-6), 0, 1)
    heat = cv2.resize((heat * 255).astype(np.uint8), (img_bgr.shape[1], img_bgr.shape[0]))
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    return cv2.addWeighted(img_bgr, 0.55, heat, 0.45, 0)


def auroc(good: list[float], bad: list[float]) -> float:
    """Probability that a random defective image scores higher than a random good one."""
    g, b = np.array(good), np.array(bad)
    return float(((b[:, None] > g[None, :]).mean() + 0.5 * (b[:, None] == g[None, :]).mean()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", choices=sorted(MODELS), default="padim", help="must match the one used in train.py")
    ap.add_argument("--images", nargs="+", required=True, help="folders (or files) of crops to score")
    ap.add_argument("--out", default="outputs", help="where heatmap overlays are written")
    ap.add_argument("--accelerator", default="cpu")
    ap.add_argument("--backbone", default=None, help="must match the --backbone used in train.py (omit for the default)")
    ap.add_argument("--no-overlays", action="store_true")
    ap.add_argument("--zone-frac", type=float, default=0.3,
                    help="decide on the anomaly map inside the brick centre only: pixels at least this fraction of the "
                         "maximum distance from the silhouette edge (0 = whole image; ignored for old loose crops)")
    args = ap.parse_args()

    model = MODELS[args.model](**({"backbone": args.backbone} if args.backbone else {}))
    engine = Engine(accelerator=args.accelerator, logger=False, enable_progress_bar=False, default_root_dir=args.out)
    ckpt = Path(args.ckpt)

    results: dict[str, list[dict]] = {}
    for f in map(Path, args.images):
        results[f.name or f.stem] = score_folder(engine, model, ckpt, f, args.zone_frac)

    # one shared colour scale so overlays are comparable across folders
        vmax = max((float(np.max(r["map"])) for rows in results.values() for r in rows if r["map"] is not None), default=1.0)

    print(f"\n{'folder':<14}{'n':>5}{'whole mean':>12}{'zone min':>10}{'zone mean':>11}{'zone max':>10}{'flagged':>10}")
    for name, rows in results.items():
        w = [r["score"] for r in rows]
        z = [r["zone"] for r in rows]
        flagged = sum(r["label"] for r in rows)
        print(f"{name:<14}{len(z):>5}{np.mean(w):>12.3f}{min(z):>10.3f}{np.mean(z):>11.3f}{max(z):>10.3f}{f'{flagged}/{len(z)}':>10}")
        if not args.no_overlays:
            d = Path(args.out) / name
            d.mkdir(parents=True, exist_ok=True)
            for r in rows:
                img = cv2.imread(str(r["path"]))
                if img is not None and r["map"] is not None:
                    cv2.imwrite(str(d / f"{r['zone']:.3f}_{r['path'].stem}.png"), overlay(img, r["map"], vmax))

    import csv
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "scores.csv", "w", newline="") as fh:  # per-frame scores, for aggregate.py
        w = csv.writer(fh)
        w.writerow(["folder", "name", "score", "zone"])
        for name, rows in results.items():
            for r in rows:
                w.writerow([name, r["path"].stem, f"{r['score']:.5f}", f"{r['zone']:.5f}"])

    names = list(results)
    if len(names) >= 2:
        bad_rows = [r for n in names[1:] for r in results[n]]
        print(f"\nfirst folder '{names[0]}' = good, the rest = defective   (AUROC: 0.5 = chance, 1.0 = perfect)")
        for label, key in (("whole image", "score"), ("centre zone ", "zone")):
            good = [r[key] for r in results[names[0]]]
            bad = [r[key] for r in bad_rows]
            thr = float(np.percentile(good, 95))  # flags only 5% of good crops
            print(f"  {label}: AUROC {auroc(good, bad):.3f}   threshold at 95th pct of good = {thr:.3f} "
                  f"-> catches {np.mean(np.array(bad) > thr):.0%} of defective")
    if not args.no_overlays:
        print(f"overlays -> {args.out}/<folder>/  (file names start with the centre-zone score)")


if __name__ == "__main__":
    main()
