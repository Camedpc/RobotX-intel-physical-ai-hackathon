"""Bowls are fixtures (pieces cut by the arm are put back together, never forgotten) and a brick carried
off by the arm keeps its id. Scripted detections make the cases exact."""

import unittest

import cv2
import numpy as np

from perception.tracking import (
    ColorBlobDetector, DetectionResult, ObjectClass, SceneTracker, TrackerConfig, TrackState, render,
)
from perception.tracking.types import Detection

from synth import BLUE, RED, run, scene

H, W = 480, 640
BLANK = np.zeros((H, W, 3), np.uint8)
CYAN_HUE = 97.0


def mk(cls, x0, y0, x1, y1, hue):
    mask = np.zeros((H, W), bool)
    mask[y0:y1, x0:x1] = True
    return Detection(cls, mask, ((x0 + x1) / 2, (y0 + y1) / 2), float(mask.sum()), hue, (x0, y0, x1 - x0, y1 - y0))


class Scripted:
    """Detector that returns whatever the test says."""

    def __init__(self):
        self.dets: list[Detection] = []

    def detect(self, bgr, height=None):
        return DetectionResult(list(self.dets), None)


class BowlFixtureTest(unittest.TestCase):
    def setUp(self):
        self.det = Scripted()
        self.tr = SceneTracker(self.det)
        self.t = 0.0
        self.det.dets = [mk(ObjectClass.BASKET, 100, 150, 540, 250, CYAN_HUE)]  # a wide, complete bowl
        self.step(5)

    def step(self, n=1, **kw):
        for _ in range(n):
            self.t += 0.1
            self.tr.update(BLANK, t=self.t, **kw)

    def keys(self):
        return [t.key for t in self.tr.tracks]

    def test_bowl_cut_in_two_by_the_arm_stays_one_bowl_without_phantoms(self):
        # left piece = the bowl, right piece = a stray same-hue "cube" (the arm hides the middle)
        self.det.dets = [mk(ObjectClass.BASKET, 100, 150, 300, 250, CYAN_HUE), mk(ObjectClass.CUBE, 470, 160, 540, 240, 98.0)]
        self.step(12)
        self.assertEqual(self.keys(), ["basket:1"])
        self.assertTrue(self.tr.get("basket:1").seen)

    def test_two_bowl_shaped_pieces_are_one_bowl_not_a_second_basket(self):
        self.det.dets = [mk(ObjectClass.BASKET, 100, 150, 250, 250, CYAN_HUE), mk(ObjectClass.BASKET, 400, 160, 540, 240, 98.0)]
        self.step(12)
        self.assertEqual(self.keys(), ["basket:1"])

    def test_only_the_far_end_of_the_bowl_visible_keeps_the_id(self):
        # centroid jumps ~180 px, far beyond the match gate, but the piece lies inside the footprint
        self.det.dets = [mk(ObjectClass.BASKET, 460, 150, 540, 250, CYAN_HUE)]
        self.step(8)
        self.assertEqual(self.keys(), ["basket:1"])
        self.assertTrue(self.tr.get("basket:1").seen)

    def test_footprint_is_not_shrunk_by_partial_views(self):
        before = int(self.tr.get("basket:1").ref_mask.sum())
        self.det.dets = [mk(ObjectClass.BASKET, 100, 150, 496, 250, CYAN_HUE)]  # 90 % of the bowl: not 'complete'
        self.step(10)
        self.assertEqual(int(self.tr.get("basket:1").ref_mask.sum()), before)

    def test_a_same_hue_brick_in_a_complete_bowl_is_still_a_cube(self):
        self.det.dets = [mk(ObjectClass.BASKET, 100, 150, 540, 250, CYAN_HUE), mk(ObjectClass.CUBE, 300, 170, 340, 210, 100.0)]
        self.step(6)
        self.assertEqual(self.keys(), ["basket:1", "cube:1"])

    def test_a_different_coloured_brick_over_a_cut_bowl_is_still_a_cube(self):
        self.det.dets = [mk(ObjectClass.BASKET, 100, 150, 300, 250, CYAN_HUE), mk(ObjectClass.CUBE, 400, 170, 440, 210, 178.0)]
        self.step(6)
        self.assertEqual(self.keys(), ["basket:1", "cube:1"])

    def test_bowls_are_never_forgotten_but_cubes_still_are(self):
        self.det.dets = [mk(ObjectClass.BASKET, 100, 150, 540, 250, CYAN_HUE), mk(ObjectClass.CUBE, 300, 300, 340, 340, 178.0)]
        self.step(6)
        self.assertEqual(self.keys(), ["basket:1", "cube:1"])
        self.det.dets = []
        self.step(100)  # 10 s with nothing detected
        self.assertEqual(self.keys(), ["basket:1"])

    def test_bowl_can_be_forgotten_when_asked(self):
        tr = SceneTracker(self.det, TrackerConfig(forget_baskets=True))
        for i in range(5):
            tr.update(BLANK, t=i * 0.1)
        self.det.dets = []
        for i in range(100):
            tr.update(BLANK, t=1 + i * 0.1)
        self.assertEqual(tr.tracks, [])

    def test_masked_view_paints_a_lost_bowl_from_its_footprint(self):
        self.det.dets = []
        self.step(3)
        self.assertFalse(self.tr.get("basket:1").seen)
        frame = np.full((H, W, 3), (200, 120, 40), np.uint8)
        out = render(frame, self.tr.tracks, ["basket:1"], "black", dilate_px=0, feather_px=0)
        self.assertTrue((out[200, 300] == frame[200, 300]).all())  # inside the footprint: colour
        self.assertEqual(int(out[400, 50].max()), 0)  # outside: black


class CarriedBrickTest(unittest.TestCase):
    """A brick under the arm that reappears touching that same arm is the brick that was carried."""

    def setUp(self):
        self.tr = SceneTracker(ColorBlobDetector())
        run(self.tr, scene(cubes=[((200, 200), RED)]), 5)
        self.assertEqual([t.key for t in self.tr.tracks], ["cube:1"])
        arm = np.zeros((H, W), bool)
        arm[160:240, 160:240] = True
        run(self.tr, scene(occluders=[(160, 160, 240, 240)]), 6, occluders=arm)  # arm over the brick
        self.assertEqual(self.tr.get("cube:1").state, TrackState.OCCLUDED)

    def sweep(self, cube_at):
        arm = np.zeros((H, W), bool)
        arm[160:240, 160:420] = True  # the arm moved right but still covers the old spot
        return run(self.tr, scene(cubes=[(cube_at, RED)], occluders=[(160, 160, 420, 240)]), 8, occluders=arm)

    def test_brick_in_the_gripper_keeps_its_id(self):
        self.sweep((434, 200))  # touches the arm
        self.assertEqual([t.key for t in self.tr.tracks], ["cube:1"])
        c1 = self.tr.get("cube:1")
        self.assertTrue(c1.seen)
        self.assertAlmostEqual(c1.centroid[0], 434, delta=3)

    def test_same_colour_brick_in_the_open_is_still_a_new_brick(self):
        self.sweep((520, 400))  # far from the arm
        self.assertEqual([t.key for t in self.tr.tracks], ["cube:1", "cube:2"])
        self.assertEqual(self.tr.get("cube:1").state, TrackState.OCCLUDED)

    def test_other_colour_next_to_the_arm_is_a_new_brick(self):
        arm = np.zeros((H, W), bool)
        arm[160:240, 160:420] = True
        run(self.tr, scene(cubes=[((434, 200), BLUE)], occluders=[(160, 160, 420, 240)]), 8, occluders=arm)
        self.assertEqual([t.key for t in self.tr.tracks], ["cube:1", "cube:2"])


if __name__ == "__main__":
    unittest.main()


class FreshSceneTest(unittest.TestCase):
    """Calibrate starts tracking afresh; a leftover 'moved' bowl is dropped when its colour is tracked elsewhere."""

    def test_reset_forgets_every_track_and_ids_start_again(self):
        det = Scripted()
        tr = SceneTracker(det)
        det.dets = [mk(ObjectClass.BASKET, 100, 150, 540, 250, CYAN_HUE), mk(ObjectClass.CUBE, 300, 300, 340, 340, 178.0)]
        for i in range(6):
            tr.update(BLANK, t=i * 0.1)
        self.assertEqual(len(tr.tracks), 2)
        tr.reset()
        self.assertEqual(tr.tracks, [])
        for i in range(6):
            tr.update(BLANK, t=1 + i * 0.1)
        self.assertEqual(sorted(t.key for t in tr.tracks), ["basket:1", "cube:1"])

    def test_a_leftover_moved_bowl_is_dropped_once_its_colour_is_tracked_elsewhere(self):
        det = Scripted()
        tr = SceneTracker(det)
        det.dets = [mk(ObjectClass.BASKET, 100, 150, 300, 250, CYAN_HUE)]
        for i in range(6):
            tr.update(BLANK, t=i * 0.1)
        arm = np.zeros(BLANK.shape[:2], bool)
        arm[140:260, 90:310] = True  # the arm hides the bowl while an identical bowl shows up far away
        det.dets = [mk(ObjectClass.BASKET, 400, 330, 600, 430, CYAN_HUE)]
        for i in range(8):
            tr.update(BLANK, t=1 + i * 0.1, occluders=arm)
        self.assertEqual(sorted(t.key for t in tr.tracks), ["basket:1", "basket:2"])  # both exist for now
        forgotten = []
        for i in range(30):  # the arm leaves: the old spot is visible and empty
            tr.update(BLANK, t=2 + i * 0.1)
            forgotten += [e for e in tr.events if e["kind"] == "FORGOT"]
        self.assertEqual([t.key for t in tr.tracks], ["basket:2"])
        self.assertEqual([e["key"] for e in forgotten], ["basket:1"])
        self.assertIn("leftover", forgotten[0]["info"])

    def test_a_moved_bowl_with_no_twin_is_kept(self):
        det = Scripted()
        tr = SceneTracker(det)
        det.dets = [mk(ObjectClass.BASKET, 100, 150, 300, 250, CYAN_HUE)]
        for i in range(6):
            tr.update(BLANK, t=i * 0.1)
        det.dets = []
        for i in range(40):
            tr.update(BLANK, t=1 + i * 0.1)
        self.assertEqual([(t.key, t.state.value) for t in tr.tracks], [("basket:1", "moved_unseen")])  # still reclaimable
