"""A low (side) camera: a brick close to it looks as big as a bowl, and a pale bluish bowl touches a cyan one."""

import unittest

import cv2
import numpy as np

from perception.tracking import ColorBlobConfig, ColorBlobDetector

H, W = 480, 640


def scene():
    """A grey table in HSV (low saturation), to draw on in HSV and convert to BGR."""
    hsv = np.zeros((H, W, 3), np.uint8)
    hsv[..., 1], hsv[..., 2] = 15, 200
    return hsv


def detect(hsv, **overrides):
    return ColorBlobDetector(ColorBlobConfig.hackathon(**overrides)).detect(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)).detections


def at(dets, x, y):
    return [d for d in dets if d.mask[y, x]]


class BigBrickTest(unittest.TestCase):
    def setUp(self):
        self.hsv = scene()
        cv2.rectangle(self.hsv, (300, 250), (375, 325), (72, 200, 150), -1)  # a green brick, 1.8 % of the image

    def test_a_brick_close_to_the_camera_is_a_cube(self):
        [d] = at(detect(self.hsv), 337, 287)
        self.assertEqual(d.cls.value, "cube")

    def test_size_alone_made_it_a_bowl(self):
        [d] = at(detect(self.hsv, big_cube_max_area_frac=None), 337, 287)
        self.assertEqual(d.cls.value, "basket")

    def test_a_square_piece_at_the_image_edge_stays_a_bowl(self):
        hsv = scene()
        cv2.rectangle(hsv, (0, 250), (75, 325), (72, 200, 150), -1)  # e.g. a bowl cut off by the frame
        [d] = at(detect(hsv), 30, 287)
        self.assertEqual(d.cls.value, "basket")

    def test_elongated_bowls_stay_bowls(self):
        hsv = scene()
        cv2.ellipse(hsv, (320, 300), (110, 30), 0, 0, 360, (94, 240, 200), -1)  # 3.3 % but aspect 3.7
        [d] = at(detect(hsv), 320, 300)
        self.assertEqual(d.cls.value, "basket")


class BowlOutlineTest(unittest.TestCase):
    def setUp(self):
        self.hsv = scene()
        cv2.ellipse(self.hsv, (200, 330), (150, 70), 0, 0, 360, (94, 245, 200), -1)  # cyan bowl
        cv2.ellipse(self.hsv, (420, 250), (110, 30), 0, 0, 360, (108, 110, 190), -1)  # pale bluish rim behind it
        cv2.rectangle(self.hsv, (330, 245), (352, 320), (108, 110, 190), -1)  # touching the cyan bowl in the image

    def test_a_bowl_does_not_spread_over_a_touching_bowl_of_a_near_colour(self):
        cyan = at(detect(self.hsv), 200, 330)
        self.assertEqual([d.cls.value for d in cyan], ["basket"])
        self.assertFalse(cyan[0].mask[250, 420])  # the bluish bowl is not part of it
        self.assertLess(cyan[0].mask.sum(), 1.1 * np.pi * 150 * 70)

    def test_without_the_colour_band_it_spread(self):
        cyan = at(detect(self.hsv, basket_hue_band=None), 200, 330)
        self.assertTrue(cyan[0].mask[250, 420])


if __name__ == "__main__":
    unittest.main()
