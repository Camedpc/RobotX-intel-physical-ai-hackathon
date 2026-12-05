#!/usr/bin/env python
"""One summary picture from score.py's overlays: score histogram + best/worst good + highest/lowest defects.

    python scripts/montage.py --overlays outputs/padim --good test_good --bad defect
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def load(folder: Path) -> list[tuple[float, np.ndarray]]:
    items = []
    for p in folder.glob("*.png"):
        try:
            items.append((float(p.name.split("_")[0]), cv2.imread(str(p))))
        except ValueError:
            pass
    return sorted(items, key=lambda x: x[0])


def tile(items, n, size, title, colour):
    row = [cv2.resize(im, (size, size)) for _, im in items[:n]]
    for t, (s, _) in zip(row, items[:n]):
        cv2.putText(t, f"{s:.2f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(t, f"{s:.2f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 1, cv2.LINE_AA)
    while len(row) < n:
        row.append(np.zeros((size, size, 3), np.uint8))
    bar = np.full((34, size * n, 3), 40, np.uint8)
    cv2.putText(bar, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, np.hstack(row)])


def histogram(good, bad, w, h=170, bad_label="defects"):
    img = np.full((h, w, 3), 255, np.uint8)
    bins = np.linspace(0, 1, 26)
    for vals, col in ((good, (80, 160, 60)), (bad, (60, 60, 210))):
        hist, _ = np.histogram(vals, bins)
        top = max(1, hist.max())
        for i, c in enumerate(hist):
            x0, x1 = int(40 + i * (w - 60) / 25), int(40 + (i + 1) * (w - 60) / 25)
            ov = img.copy()
            cv2.rectangle(ov, (x0, h - 28), (x1 - 1, h - 28 - int((h - 50) * c / top)), col, -1)
            img = cv2.addWeighted(ov, 0.6, img, 0.4, 0)
    cv2.putText(img, f"anomaly score 0 -> 1   green = good (held out)   red = {bad_label}", (40, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.line(img, (40, h - 28), (w - 20, h - 28), (0, 0, 0), 1)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlays", default="outputs/padim")
    ap.add_argument("--good", default="test_good")
    ap.add_argument("--bad", default="defect")
    ap.add_argument("--bad-label", default="DEFECTS", help="name for the defect group in the titles, e.g. 'FAKE DEFECTS' or 'REAL DEFECTS'")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--size", type=int, default=160)
    a = ap.parse_args()
    root = Path(a.overlays)
    good, bad = load(root / a.good), load(root / a.bad)
    w = a.n * a.size
    sheet = np.vstack([
        histogram([s for s, _ in good], [s for s, _ in bad], w, bad_label=a.bad_label.lower()),
        tile(good, a.n, a.size, "GOOD held-out: lowest scores (model is happy)", (120, 255, 120)),
        tile(good[::-1], a.n, a.size, "GOOD held-out: highest scores (false alarms - what looks unusual?)", (120, 255, 120)),
        tile(bad[::-1], a.n, a.size, f"{a.bad_label}: highest scores (caught)", (120, 120, 255)),
        tile(bad, a.n, a.size, f"{a.bad_label}: lowest scores (missed)", (120, 120, 255)),
    ])
    out = root / "summary.png"
    cv2.imwrite(str(out), sheet)
    print(out)


if __name__ == "__main__":
    main()
