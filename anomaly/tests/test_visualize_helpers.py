"""Tests for the helpers of scripts/visualize_video.py that need no model."""
import random
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cube_crop as cc  # noqa: E402
import visualize_video as vv  # noqa: E402


def scene():
    f = np.full((360, 640, 3), 225, np.uint8)
    cv2.rectangle(f, (250, 150), (350, 230), (40, 160, 40), -1)
    return f


class VisualizeHelpers(unittest.TestCase):
    def crop(self):
        f = scene()
        m = cc.cube_mask(f, 300, 190, 8000, 70, 22, 90)
        return cc.tight_crop(f, cc.hull_fill(m, frame=f))[0]

    def test_paint_mark_stays_inside_the_brick_and_is_dark(self):
        crop = self.crop()
        out = vv.paint_mark(crop, random.Random(0))
        changed = np.abs(out.astype(int) - crop.astype(int)).sum(2) > 0
        self.assertTrue(changed.any())
        mask = cc.mask_from_crop(crop)
        self.assertFalse((changed & ~mask).any())
        self.assertLess(float(out[changed].mean()), 60)

    def test_stages_returns_every_mask(self):
        f = scene()
        det = vv.Detector(70, 22, min_sat=90)
        st = vv.stages(f, det, "hull", 70, 22, 90)
        for k in ("strong", "weak", "raw", "sil", "box"):
            self.assertIn(k, st)
        self.assertTrue(st["sil"].sum() >= st["raw"].sum() * 0.99)

    def test_stages_none_without_a_brick(self):
        det = vv.Detector(70, 22, min_sat=90)
        self.assertIsNone(vv.stages(np.full((360, 640, 3), 225, np.uint8), det, "hull", 70, 22, 90))


if __name__ == "__main__":
    unittest.main()
