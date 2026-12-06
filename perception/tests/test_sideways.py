"""A real low-angle ("sideways") frame from the live app: the camera sits at table level, a wall and shelf fill the
upper half, objects overlap in the image. Detection must keep working there, not only from a high angle."""

import unittest
from pathlib import Path

import cv2

from perception.tracking import ColorBlobConfig, ColorBlobDetector

FRAME = Path(__file__).parent / "fixtures" / "sideways_view.webp"
# the table as the user drew it on this view (normalised polygon)
ROI = ((0.08906, 0.54167), (0.6625, 0.50278), (0.99453, 0.80417), (0.98906, 0.99167), (0.08828, 0.98472))


def detect(roi=ROI, **cfg):
    config = ColorBlobConfig.hackathon(**cfg)
    config.roi = roi
    return ColorBlobDetector(config).detect(cv2.imread(str(FRAME))).detections


class SidewaysViewTest(unittest.TestCase):
    def test_all_bowls_and_bricks_are_found_at_the_default_processing_width(self):
        dets = detect()
        baskets = sorted(round(d.centroid[0]) for d in dets if d.cls.value == "basket")
        cubes = sorted(round(d.centroid[0]) for d in dets if d.cls.value == "cube")
        self.assertEqual(len(baskets), 3)  # cyan (left), orange, lavender (right)
        self.assertAlmostEqual(baskets[0], 291, delta=25)
        self.assertAlmostEqual(baskets[1], 623, delta=15)
        self.assertAlmostEqual(baskets[2], 888, delta=15)
        self.assertEqual(len(cubes), 3)  # green, blue, red
        self.assertAlmostEqual(cubes[2], 570, delta=15)  # the red brick

    def test_outlines_are_full_size_masks(self):
        for d in detect():
            self.assertEqual(d.mask.shape, (718, 1280))
            self.assertTrue(d.mask[int(d.centroid[1]), int(d.centroid[0])] or d.cls.value == "basket")

    def test_the_roi_is_what_keeps_the_wall_out(self):
        """Without it the bluish wall / shelf / shadows merge everything into one huge blob. In a low view the ROI is
        part of the setup: draw it on the table after moving the camera."""
        with_roi = max(d.area for d in detect())
        without = max(d.area for d in detect(roi=None))
        self.assertLess(with_roi, 60_000)
        # Without the ROI a bluish wall-and-shelf piece is still far bigger than any real object. (It used to exceed
        # 250 000 px; since a bowl keeps only pixels of its own colour, `basket_hue_band`, it is about 120 000.)
        self.assertGreater(without, 100_000)
        self.assertGreater(without, 2 * with_roi)


if __name__ == "__main__":
    unittest.main()
