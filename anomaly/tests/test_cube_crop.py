"""Tests for scripts/cube_crop.py (tight, background-free crops) and the centre-zone score. Synthetic scenes only."""
import random
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cube_crop as cc  # noqa: E402
import make_fake_defects as mfd  # noqa: E402

GREEN = (40, 160, 40)
HUE, TOL = 70, 22


def scene(gripper=True, glare=True, bowl=True):
    """White table, a green brick (cx 300, cy 200, 100 x 70) with a white glare spot inside it, a white gripper
    touching its right edge and covering a corner, and a big green bowl elsewhere."""
    f = np.full((360, 640, 3), 225, np.uint8)
    cv2.rectangle(f, (250, 165), (350, 235), GREEN, -1)
    if glare:
        cv2.circle(f, (290, 195), 9, (250, 250, 250), -1)  # enclosed by brick colour
    if gripper:
        cv2.rectangle(f, (350, 150), (420, 250), (245, 245, 245), -1)  # white, touches the brick's right edge
        cv2.rectangle(f, (330, 165), (350, 185), (245, 245, 245), -1)  # and bites its top-right corner
    if bowl:
        cv2.circle(f, (520, 100), 60, GREEN, -1)
    return f


def make(frame=None):
    f = scene() if frame is None else frame
    m = cc.cube_mask(f, 300, 200, 7000, HUE, TOL)
    assert m is not None
    return f, m


class CubeMask(unittest.TestCase):
    def test_finds_the_brick_not_the_bowl(self):
        _, m = make()
        ys, xs = np.nonzero(m)
        self.assertLess(xs.max(), 360)
        self.assertAlmostEqual(xs.mean(), 297, delta=8)

    def test_enclosed_glare_is_kept_in_the_mask(self):
        _, m = make()
        self.assertTrue(m[195, 290])

    def test_gripper_is_not_in_the_mask(self):
        _, m = make()
        self.assertFalse(m[200, 380])
        self.assertFalse(m[175, 340])

    def test_nothing_there_returns_none(self):
        self.assertIsNone(cc.cube_mask(np.full((360, 640, 3), 225, np.uint8), 300, 200, 7000, HUE, TOL))

    def test_big_ring_hole_is_not_filled(self):
        m = np.zeros((100, 100), np.uint8)
        cv2.rectangle(m, (10, 10), (90, 90), 255, -1)
        cv2.rectangle(m, (25, 25), (75, 75), 0, -1)  # hole = 39% of the outer area
        self.assertEqual(cc.fill_holes(m)[50, 50], 0)
        cv2.rectangle(m, (10, 10), (90, 90), 255, -1)
        cv2.rectangle(m, (45, 45), (55, 55), 0, -1)  # small hole
        self.assertEqual(cc.fill_holes(m)[50, 50], 255)


class HullFill(unittest.TestCase):
    def test_hollow_dark_interior_is_included(self):
        m = np.zeros((200, 200), bool)
        m[40:160, 40:160] = True
        m[70:130, 70:130] = False                       # dark hollow: 25% of the brick, not enclosed-filled by size rule
        m[40:160, 100:110] = True                       # a bridge so it is one blob; hole still big
        h = cc.hull_fill(m)
        self.assertTrue(h[100, 85] and h[100, 120])
        self.assertAlmostEqual(h.sum(), 120 * 120, delta=400)

    def test_spike_does_not_stretch_the_hull(self):
        m = np.zeros((200, 300), bool)
        m[60:140, 60:160] = True
        m[98:102, 160:260] = True                       # thin finger-like spike
        h = cc.hull_fill(m)
        self.assertFalse(h[100, 240])
        self.assertTrue(h[100, 100])

    def test_pale_background_in_a_hull_corner_is_not_added(self):
        f = np.full((200, 200, 3), 225, np.uint8)
        tri = np.array([[40, 160], [160, 160], [100, 40]], np.int32)   # a triangle brick: hull == itself
        cv2.fillPoly(f, [tri], GREEN)
        m = np.zeros((200, 200), bool)
        m[cv2.fillPoly(np.zeros((200, 200), np.uint8), [tri], 1) > 0] = True
        m[130:152, 85:115] = False                        # missing chunk (an open notch), pale table showing in the frame
        m[152:, 85:115] = False
        f[130:162, 85:115] = 225
        h = cc.hull_fill(m, frame=f)
        self.assertFalse(h[140, 100])                     # pale -> not added
        f[130:162, 85:115] = (20, 40, 20)                 # dark green-black instead
        self.assertTrue(cc.hull_fill(m, frame=f)[140, 100])

    def test_white_gripper_beside_the_brick_stays_out(self):
        f, m = make()
        h = cc.hull_fill(m)
        self.assertFalse(h[200, 380])
        self.assertTrue(h[195, 290])


class QuadFill(unittest.TestCase):
    TRUE = np.zeros((200, 200), np.uint8)
    cv2.fillPoly(TRUE, [np.array([[40, 60], [150, 40], [170, 150], [60, 170]], np.int32)], 1)
    TRUE = TRUE.astype(bool)

    def iou(self, a):
        return (a & self.TRUE).sum() / (a | self.TRUE).sum()

    def test_cut_corner_of_a_parallelogram_is_restored(self):
        m = self.TRUE.astype(np.uint8)
        cv2.fillPoly(m, [np.array([[110, 30], [180, 30], [180, 100]], np.int32)], 0)   # big diagonal bite off one corner
        m = m.astype(bool)
        q, used = cc.quad_fill(m)
        self.assertTrue(used)
        self.assertGreater(self.iou(q), self.iou(cc.hull_fill(m)) + 0.02)               # better than the plain hull
        self.assertGreater(self.iou(q), 0.97)

    def test_hexagon_outline_falls_back_to_the_hull(self):
        hx = np.zeros((200, 200), np.uint8)
        cv2.fillPoly(hx, [np.array([[100, 20], [170, 60], [170, 130], [100, 170], [30, 130], [30, 60]], np.int32)], 1)
        q, used = cc.quad_fill(hx.astype(bool))
        self.assertFalse(used)
        self.assertEqual(int(q.sum()), int(cc.hull_fill(hx.astype(bool)).sum()))

    def test_enclosing_quad_has_four_corners(self):
        poly = np.array([[124, 45], [157, 78], [169, 149], [60, 168], [41, 61]], float)
        self.assertEqual(len(cc.enclosing_quad(poly)), 4)

    def test_estimate_hue_finds_red(self):
        f = np.full((100, 100, 3), 225, np.uint8)
        cv2.rectangle(f, (30, 30), (70, 70), (60, 30, 200), -1)
        h = cc.estimate_hue(f, 50, 50, 1600)
        self.assertTrue(h is not None and (h > 165 or h < 8))


class TightCrop(unittest.TestCase):
    def test_background_gripper_and_bowl_are_gone_but_glare_stays(self):
        f, m = make()
        crop, cm = cc.tight_crop(f, m, size=224)
        self.assertEqual(crop.shape, (224, 224, 3))
        outside = crop[~cm]
        self.assertTrue((outside == cc.FILL).all())
        white = np.all(crop > 235, axis=2)
        self.assertGreater(white[cm].sum(), 100)          # the glare spot is still visible inside the brick
        self.assertEqual(int((white & ~cm).sum()), 0)     # no table / gripper white outside the brick

    def test_crop_is_tight_and_centred(self):
        f, m = make()
        _, cm = cc.tight_crop(f, m, size=224, margin=0.06)
        ys, xs = np.nonzero(cm)
        self.assertGreater(xs.max() - xs.min(), 224 * 0.85)  # long side fills the crop
        self.assertAlmostEqual((xs.min() + xs.max()) / 2, 112, delta=6)
        self.assertAlmostEqual((ys.min() + ys.max()) / 2, 112, delta=6)

    def test_same_brick_elsewhere_gives_same_crop(self):
        f1, m1 = make()
        shifted = np.roll(f1, (60, -90), axis=(0, 1))
        m2 = cc.cube_mask(shifted, 210, 260, 7000, HUE, TOL)
        c1, _ = cc.tight_crop(f1, m1)
        c2, _ = cc.tight_crop(shifted, m2)
        self.assertLess(float(np.abs(c1.astype(int) - c2.astype(int)).mean()), 3.0)

    def test_mask_roundtrip_from_saved_crop(self):
        f, m = make()
        crop, cm = cc.tight_crop(f, m)
        rec = cc.mask_from_crop(crop)
        iou = (rec & cm).sum() / (rec | cm).sum()
        self.assertGreater(iou, 0.97)

    def test_loose_crop_has_no_mask(self):
        f, _ = make()
        self.assertIsNone(cc.mask_from_crop(cv2.resize(f[100:300, 200:400], (224, 224))))
        self.assertIsNone(cc.zone_for_crop(cv2.resize(f[100:300, 200:400], (224, 224))))


class Zone(unittest.TestCase):
    def test_zone_is_inside_the_mask_and_away_from_the_edge(self):
        f, m = make()
        crop, cm = cc.tight_crop(f, m)
        z = cc.zone_for_crop(crop, 0.3)
        self.assertTrue((z & ~cm).sum() == 0)
        self.assertLess(z.sum(), cm.sum() * 0.8)
        self.assertGreater(z.sum(), cm.sum() * 0.2)

    def test_zone_score_ignores_the_silhouette_edge(self):
        f, m = make()
        crop, cm = cc.tight_crop(f, m)
        z = cc.zone_for_crop(crop, 0.3)
        amap = np.zeros((56, 56), np.float32)
        amap[28, 3] = 1.0                                 # hot spot on the left edge of the brick
        self.assertEqual(cc.zone_score(amap, z), 0.0)
        amap[28, 28] = 0.7                                # hot spot at the centre
        self.assertAlmostEqual(cc.zone_score(amap, z), 0.7)
        self.assertEqual(cc.zone_score(amap, None), 1.0)  # no zone -> whole map


class FakeDefects(unittest.TestCase):
    def test_flaws_stay_inside_the_brick_and_background_is_untouched(self):
        f, m = make()
        crop, cm = cc.tight_crop(f, m)
        rng = random.Random(1)
        for kind in mfd.KINDS:
            out = mfd.add_defect(crop, kind, rng)
            self.assertTrue((out[~cm] == cc.FILL).all(), kind)
            self.assertGreater(int(np.abs(out.astype(int) - crop.astype(int)).sum()), 0, kind)
            ys, xs = np.nonzero(np.abs(out.astype(int) - crop.astype(int)).sum(2) > 0)
            z = cc.zone_for_crop(crop, 0.1)
            self.assertGreater(z[ys, xs].mean(), 0.6, kind)  # flaw is mostly in the middle part of the brick


if __name__ == "__main__":
    unittest.main()
