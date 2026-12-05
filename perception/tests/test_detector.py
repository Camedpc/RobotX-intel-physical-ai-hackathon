import unittest
from pathlib import Path

import cv2

from perception.tracking import ColorBlobDetector, ObjectClass

from synth import BLUE, GREEN, RED, scene

FIXTURE = Path(__file__).parent / "fixtures" / "scene.webp"


class DetectorTest(unittest.TestCase):
    def test_synthetic_classes_by_size(self):
        img = scene(cubes=[((100, 100), RED), ((200, 100), GREEN)], baskets=[((450, 300), BLUE)])
        dets = ColorBlobDetector().detect(img).detections
        self.assertEqual(sorted(d.cls.value for d in dets), ["basket", "cube", "cube"])

    def test_cube_inside_basket_is_split_out(self):
        img = scene(baskets=[((300, 240), BLUE)], cubes=[((300, 240), RED)])
        dets = ColorBlobDetector().detect(img).detections
        self.assertEqual(sorted(d.cls.value for d in dets), ["basket", "cube"])
        cube = next(d for d in dets if d.cls is ObjectClass.CUBE)
        basket = next(d for d in dets if d.cls is ObjectClass.BASKET)
        self.assertTrue(basket.mask[240, 300])  # basket mask stays solid under the cube
        self.assertLess(min(abs(cube.hue - 0), abs(cube.hue - 180)), 5)  # red

    def test_touching_bricks_of_different_colours_are_two_detections(self):
        img = scene(cubes=[((100, 100), RED), ((130, 100), BLUE)])  # edges touch
        dets = ColorBlobDetector().detect(img).detections
        self.assertEqual(len(dets), 2)
        self.assertEqual(sorted(round(d.hue) % 180 for d in dets), [0, 120])  # hue is circular: 180 == 0

    def test_real_scene_photo(self):
        img = cv2.imread(str(FIXTURE))
        self.assertIsNotNone(img)
        res = ColorBlobDetector().detect(img)
        cubes = [d for d in res.detections if d.cls is ObjectClass.CUBE]
        baskets = [d for d in res.detections if d.cls is ObjectClass.BASKET]
        self.assertEqual(len(cubes), 3, "2 red + 1 blue brick (red wire on the arm must be filtered)")
        self.assertEqual(len(baskets), 2, "blue and orange bowl")
        hues = sorted(round(d.hue) for d in cubes)
        self.assertLessEqual(hues[0], 6)  # red (wraps at 0/180)
        self.assertGreaterEqual(hues[-1], 95)  # blue


if __name__ == "__main__":
    unittest.main()
