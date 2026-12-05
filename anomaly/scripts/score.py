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

MODELS = {"padim": Padim, "patchcore": Patchcore}


def score_folder(engine: Engine, model, ckpt: Path, folder: Path) -> list[dict]:
    """Return one dict per image: path, score, label, anomaly map (H x W float)."""
    batches = engine.predict(model=model, ckpt_path=ckpt, data_path=folder)
    rows = []
    for b in batches or []:
        scores = b.pred_score.flatten().tolist()
        labels = b.pred_label.flatten().tolist()
        for i, path in enumerate(b.image_path):
            amap = b.anomaly_map[i].squeeze().cpu().numpy() if b.anomaly_map is not None else None
            rows.append({"path": Path(path), "score": scores[i], "label": bool(labels[i]), "map": amap})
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
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args()

    model = MODELS[args.model]()
    engine = Engine(accelerator=args.accelerator, logger=False, enable_progress_bar=False, default_root_dir=args.out)
    ckpt = Path(args.ckpt)

    results: dict[str, list[dict]] = {}
    for f in map(Path, args.images):
        results[f.name or f.stem] = score_folder(engine, model, ckpt, f)

    # one shared colour scale so overlays are comparable across folders
    all_scores = [r["score"] for rows in results.values() for r in rows]
    vmax = max((float(np.max(r["map"])) for rows in results.values() for r in rows if r["map"] is not None), default=1.0)

    print(f"\n{'folder':<14}{'n':>5}{'min':>8}{'mean':>8}{'max':>8}{'flagged':>10}")
    for name, rows in results.items():
        s = [r["score"] for r in rows]
        flagged = sum(r["label"] for r in rows)
        print(f"{name:<14}{len(s):>5}{min(s):>8.3f}{np.mean(s):>8.3f}{max(s):>8.3f}{f'{flagged}/{len(s)}':>10}")
        if not args.no_overlays:
            d = Path(args.out) / name
            d.mkdir(parents=True, exist_ok=True)
            for r in rows:
                img = cv2.imread(str(r["path"]))
                if img is not None and r["map"] is not None:
                    cv2.imwrite(str(d / f"{r['score']:.3f}_{r['path'].stem}.png"), overlay(img, r["map"], vmax))

    names = list(results)
    if len(names) >= 2:
        good = [r["score"] for r in results[names[0]]]
        bad = [r["score"] for n in names[1:] for r in results[n]]
        print(f"\nAUROC of '{names[0]}' (good) vs the rest (defective): {auroc(good, bad):.3f}  (0.5 = chance, 1.0 = perfect)")
        thr = (np.percentile(good, 95) + 0)  # threshold that flags only 5% of good crops
        print(f"threshold at 95th percentile of good scores = {thr:.3f} -> catches "
              f"{np.mean(np.array(bad) > thr):.0%} of defective")
    if not args.no_overlays:
        print(f"overlays -> {args.out}/<folder>/  (file names start with the score)")


if __name__ == "__main__":
    main()
