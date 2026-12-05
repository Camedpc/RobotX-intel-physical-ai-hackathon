"""The cubes-in-plate counter on synthetic scenes (a lavender plate on a grey table, saturated bricks) and the live app's overlay."""

import unittest

import cv2
import numpy as np

from perception.app import LiveApp
from perception.plate import PlateConfig, PlateCounter, count_cubes_in_plate, draw_plate
from perception.tracking import ColorBlobDetector, SceneTracker

W, H = 640, 480
TABLE = (200, 200, 200)
LAVENDER = (176, 128, 133)  # BGR, ~ H123 S70 V176
RED, BLUE, GREEN, CREAM = (0, 0, 220), (200, 80, 0), (0, 140, 0), (60, 170, 240)
PLATE_C, PLATE_AX = (130, 300), (110, 60)
SPOTS = [(90, 285), (140, 275), (180, 305), (110, 325), (150, 325)]  # well inside the plate


def scene(colours=(), outside=(), whites=(), plate=True):
    img = np.full((H, W, 3), TABLE, np.uint8)
    if plate:
        cv2.ellipse(img, PLATE_C, PLATE_AX, 0, 0, 360, LAVENDER, -1)
    for (cx, cy), col in zip(SPOTS, colours):
        cv2.rectangle(img, (cx - 16, cy - 14), (cx + 16, cy + 14), col, -1)
    for (cx, cy), col in outside:
        cv2.rectangle(img, (cx - 16, cy - 14), (cx + 16, cy + 14), col, -1)
    for x0, y0, x1, y1 in whites:
        cv2.rectangle(img, (x0, y0), (x1, y1), (245, 245, 245), -1)
    return img


class CountTest(unittest.TestCase):
    def test_empty_plate_is_empty(self):
        r = count_cubes_in_plate(scene())
        self.assertTrue(r.plate_found)
        self.assertEqual(r.count, 0)
        self.assertFalse(r.has_cubes)

    def test_counts_cubes_of_different_colours(self):
        for n in range(1, 6):
            r = count_cubes_in_plate(scene([RED, BLUE, GREEN, CREAM, RED][:n]))
            self.assertEqual(r.count, n, f"{n} cubes")
            self.assertTrue(r.has_cubes)

    def test_touching_cubes_of_different_colours_are_separate(self):
        img = scene()
        cv2.rectangle(img, (95, 270), (125, 300), RED, -1)
        cv2.rectangle(img, (125, 270), (155, 300), BLUE, -1)  # shares an edge with the red one
        self.assertEqual(count_cubes_in_plate(img).count, 2)

    def test_cubes_outside_the_plate_are_not_counted(self):
        r = count_cubes_in_plate(scene([RED], outside=[((400, 200), GREEN), ((300, 420), BLUE)]))
        self.assertEqual(r.count, 1)

    def test_no_plate(self):
        r = count_cubes_in_plate(scene(plate=False))
        self.assertFalse(r.plate_found)
        self.assertFalse(r.has_cubes)
        self.assertFalse(r.is_empty)  # "no plate" must not read as "plate empty"

    def test_resolution_does_not_matter(self):
        big = cv2.resize(scene([RED, BLUE, GREEN]), (1280, 960), interpolation=cv2.INTER_LINEAR)
        self.assertEqual(count_cubes_in_plate(big).count, 3)

    def test_manual_plate_polygon(self):
        roi = ((20 / W, 220 / H), (250 / W, 220 / H), (250 / W, 380 / H), (20 / W, 380 / H))
        r = count_cubes_in_plate(scene([RED, GREEN]), config=PlateConfig(plate_roi=roi))
        self.assertEqual(r.count, 2)

    def test_depth_ignores_a_carried_cube(self):
        img = scene([RED, BLUE])
        depth = np.full((H, W), 0.60, np.float32)
        depth[(SPOTS[1][1] - 14):(SPOTS[1][1] + 14), (SPOTS[1][0] - 16):(SPOTS[1][0] + 16)] = 0.40  # 20 cm above the plate
        self.assertEqual(count_cubes_in_plate(img, depth).count, 1)
        self.assertEqual(count_cubes_in_plate(img).count, 2)  # without depth it is a cube like any other


class StreamTest(unittest.TestCase):
    def feed(self, counter, img, n):
        r = None
        for _ in range(n):
            r = counter.update(img)
        return r

    def test_empty_settles(self):
        c = PlateCounter()
        self.assertFalse(c.update(scene()).is_empty)  # one frame is not enough to call it empty
        self.assertTrue(self.feed(c, scene(), 8).is_empty)

    def test_taking_the_cubes_one_by_one(self):
        c = PlateCounter()
        full = [RED, BLUE, GREEN]
        for n in (3, 2, 1, 0):
            r = self.feed(c, scene(full[:n]), 20)
            self.assertEqual(r.count, n)
            self.assertEqual(r.is_empty, n == 0)

    def test_arm_over_the_plate_holds_the_count(self):
        c = PlateCounter()
        self.feed(c, scene([RED, BLUE, GREEN]), 20)
        # a big white arm hides the cubes: the number must not drop to 0 and the frame must be flagged
        r = self.feed(c, scene([RED, BLUE, GREEN], whites=[(40, 230, 240, 370)]), 20)
        self.assertEqual(r.count, 3)
        self.assertFalse(r.reliable)
        self.assertFalse(r.is_empty)

    def test_one_bad_frame_does_not_flicker(self):
        c = PlateCounter()
        self.feed(c, scene([RED, BLUE]), 20)
        self.assertEqual(c.update(scene([RED])).count, 2)  # a single odd frame
        self.assertEqual(self.feed(c, scene([RED, BLUE]), 3).count, 2)

    def test_plate_moved_is_found_again(self):
        c = PlateCounter(PlateConfig(lost_after=10))
        self.feed(c, scene([RED, BLUE]), 10)
        moved = np.full((H, W, 3), TABLE, np.uint8)
        cv2.ellipse(moved, (480, 150), PLATE_AX, 0, 0, 360, LAVENDER, -1)
        cv2.rectangle(moved, (470, 140), (500, 160), GREEN, -1)
        r = self.feed(c, moved, 40)
        self.assertTrue(r.plate_found)
        self.assertEqual(r.count, 1)

    def test_draw_plate_marks_the_cubes(self):
        img = scene([RED, BLUE])
        out = draw_plate(img, count_cubes_in_plate(img))
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(int(np.abs(out.astype(int) - img.astype(int)).sum()), 0)


class LiveAppOverlayTest(unittest.TestCase):
    def app(self, plate=True):
        det = ColorBlobDetector()
        return LiveApp(SceneTracker(det), det, plate_counter=PlateCounter() if plate else None)

    def test_counter_is_shown_in_the_tracking_view(self):
        img = scene([RED, BLUE, GREEN])
        with_plate, without = self.app(), self.app(plate=False)
        with_plate.update_plate(img, force=True)
        self.assertEqual(with_plate.plate.count, 3)
        a, _ = with_plate.compose(img, [], now=0.0)
        b, _ = without.compose(img, [], now=0.0)
        self.assertGreater(int(np.abs(a.astype(int) - b.astype(int)).sum()), 1000)  # banner + plate outline drawn
        self.assertIsNone(without.plate)

    def test_not_found_and_empty_states_draw(self):
        app = self.app()
        for img in (scene(plate=False), scene()):
            app.plate_counter.reset()
            app.update_plate(img, force=True)
            app.compose(img, [], now=0.0)  # must not raise
        self.assertTrue(app.plate.is_empty or app.plate.count == 0)

    def test_throttled_to_every_nth_frame(self):
        app = self.app()
        img = scene([RED])
        app.update_plate(img)  # first call always runs
        first = app.plate
        app.update_plate(scene([RED, BLUE]))
        self.assertIs(app.plate, first)  # skipped


if __name__ == "__main__":
    unittest.main()
