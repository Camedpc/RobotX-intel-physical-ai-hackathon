"""The cubes-in-work-area counter and its stop signal: synthetic scenes (grey table, plates, arm, cables) and the live app overlay."""

import unittest

import cv2
import numpy as np

from perception.app import LiveApp
from perception.tracking import ColorBlobDetector, SceneTracker
from perception.workarea import WorkAreaConfig, WorkAreaCounter, count_cubes_in_work_area, draw_work_area

W, H = 640, 480
TABLE = (200, 200, 200)
RED, BLUE, GREEN, CREAM = (0, 0, 220), (200, 80, 0), (0, 140, 0), (110, 190, 240)
DARK_GREEN = (10, 60, 0)
ORANGE_PLATE, CYAN_PLATE = (0, 90, 255), (200, 200, 0)
AREA = ((0.36, 0.50), (0.64, 0.50), (0.64, 0.68), (0.36, 0.68))  # x 230..410, y 240..326
SPOTS = [(260, 285), (300, 285), (340, 285), (380, 285)]  # four slots inside the area


def scene(colours=(), plates=True, extra=()):
    img = np.full((H, W, 3), TABLE, np.uint8)
    if plates:  # a big orange plate and a cyan one reaching into the area's edge
        cv2.ellipse(img, (520, 400), (120, 70), 0, 0, 360, ORANGE_PLATE, -1)
        cv2.ellipse(img, (150, 380), (130, 80), 0, 0, 360, CYAN_PLATE, -1)
    for (cx, cy), col in zip(SPOTS, colours):
        cv2.rectangle(img, (cx - 14, cy - 13), (cx + 14, cy + 13), col, -1)
    for kind, args in extra:
        if kind == "rect":
            cv2.rectangle(img, *args)
        elif kind == "line":
            cv2.line(img, *args)
    return img


class CountTest(unittest.TestCase):
    def test_empty_area(self):
        r = count_cubes_in_work_area(scene())
        self.assertEqual(r.count, 0)
        self.assertFalse(r.too_many)

    def test_one_cube_is_normal(self):
        for col in (RED, BLUE, GREEN, CREAM, DARK_GREEN):
            r = count_cubes_in_work_area(scene([col]))
            self.assertEqual((r.count, r.too_many), (1, False), col)

    def test_several_cubes_is_too_many(self):
        for n in (2, 3, 4):
            r = count_cubes_in_work_area(scene([RED, BLUE, GREEN, CREAM][:n]))
            self.assertEqual(r.count, n)
            self.assertTrue(r.too_many)

    def test_touching_cubes_of_different_colours(self):
        img = scene()
        cv2.rectangle(img, (286, 272), (314, 298), RED, -1)
        cv2.rectangle(img, (314, 272), (342, 298), BLUE, -1)
        self.assertEqual(count_cubes_in_work_area(img).count, 2)

    def test_cubes_outside_the_area_are_ignored(self):
        img = scene([RED])
        cv2.rectangle(img, (40, 100), (70, 128), BLUE, -1)  # in the plate / elsewhere on the table
        cv2.rectangle(img, (560, 120), (590, 148), GREEN, -1)
        self.assertEqual(count_cubes_in_work_area(img).count, 1)

    def test_plates_are_not_cubes(self):
        img = scene()
        cv2.ellipse(img, (320, 330), (150, 60), 0, 0, 360, CYAN_PLATE, -1)  # a plate whose centre is in the area
        cv2.rectangle(img, (286, 272), (314, 298), RED, -1)  # and a cube lying on it
        self.assertEqual(count_cubes_in_work_area(img).count, 1)

    def test_thin_cables_are_not_cubes(self):
        img = scene([RED], extra=[("line", ((250, 245), (400, 320), (0, 0, 200), 3))])
        self.assertEqual(count_cubes_in_work_area(img).count, 1)

    def test_resolution_does_not_matter(self):
        big = cv2.resize(scene([RED, BLUE]), (1280, 960), interpolation=cv2.INTER_LINEAR)
        self.assertEqual(count_cubes_in_work_area(big).count, 2)

    def test_custom_area_and_limit(self):
        cfg = WorkAreaConfig(area=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), max_cubes=2)
        img = scene([RED, BLUE], plates=False)
        cv2.rectangle(img, (40, 100), (70, 128), GREEN, -1)
        r = count_cubes_in_work_area(img, cfg)
        self.assertEqual((r.count, r.too_many), (3, True))
        self.assertFalse(count_cubes_in_work_area(scene([RED, BLUE], plates=False), cfg).too_many)  # 2 is allowed now


class StopSignalTest(unittest.TestCase):
    def test_stop_needs_a_few_frames_then_releases(self):
        c = WorkAreaCounter()
        one, two = scene([RED]), scene([RED, BLUE])
        for _ in range(5):
            self.assertFalse(c.update(one).too_many)
        self.assertFalse(c.update(two).too_many)  # 1st frame above the limit
        self.assertFalse(c.update(two).too_many)
        self.assertTrue(c.update(two).too_many)  # 3rd in a row: stop
        for _ in range(7):
            self.assertTrue(c.update(one).too_many)  # still stopped: release needs 8 clear frames
        self.assertFalse(c.update(one).too_many)

    def test_one_noisy_frame_does_not_stop_or_release(self):
        c = WorkAreaCounter()
        for _ in range(6):
            c.update(scene([RED]))
        self.assertFalse(c.update(scene([RED, BLUE])).too_many)
        for _ in range(3):
            self.assertFalse(c.update(scene([RED])).too_many)
        for _ in range(3):
            c.update(scene([RED, BLUE]))
        self.assertTrue(c.last.too_many)
        c.update(scene([RED]))
        self.assertTrue(c.update(scene([RED, BLUE])).too_many)  # a single clear frame does not release it

    def test_count_is_stable(self):
        c = WorkAreaCounter()
        for _ in range(6):
            c.update(scene([RED]))
        self.assertEqual(c.update(scene()).count, 1)  # one empty frame (e.g. arm hides the cube) does not change the count
        self.assertEqual(c.last.raw_count, 0)

    def test_draw(self):
        img = scene([RED, BLUE])
        out = draw_work_area(img, count_cubes_in_work_area(img))
        self.assertGreater(int(np.abs(out.astype(int) - img.astype(int)).sum()), 0)


class LiveAppTest(unittest.TestCase):
    def app(self, on=True):
        det = ColorBlobDetector()
        return LiveApp(SceneTracker(det), det, work_area_counter=WorkAreaCounter() if on else None)

    def test_banner_and_stop_state(self):
        base = self.app(on=False).compose(scene([RED, BLUE]), [], now=0.0)[0]
        app = self.app()
        for _ in range(3):
            app.update_work_area(scene([RED, BLUE]), force=True)
        self.assertTrue(app.work_area.too_many)
        shown = app.compose(scene([RED, BLUE]), [], now=0.0)[0]
        self.assertGreater(int(np.abs(shown.astype(int) - base.astype(int)).sum()), 1000)
        red = (shown[..., 2] > 200) & (shown[..., 1] < 90) & (shown[..., 0] < 90)
        self.assertGreater(int(red.sum()), 300)  # the red STOP banner / outline

    def test_off_by_default(self):
        app = self.app(on=False)
        app.update_work_area(scene([RED]), force=True)
        self.assertIsNone(app.work_area)

    def test_throttled(self):
        app = self.app()
        app.update_work_area(scene([RED]))  # the first call always runs
        app.update_work_area(scene([RED]))  # 2nd frame: runs
        second = app.work_area
        app.update_work_area(scene([RED, BLUE]))  # 3rd frame: skipped
        self.assertIs(app.work_area, second)
        app.update_work_area(scene([RED, BLUE]))  # 4th: runs
        self.assertIsNot(app.work_area, second)


if __name__ == "__main__":
    unittest.main()
