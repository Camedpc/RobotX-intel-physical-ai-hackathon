"""Bricks that hands / the arm pick up and put down elsewhere keep their ids (found on the first live recording)."""

import unittest

import cv2
import numpy as np

from perception.tracking import ColorBlobDetector, ObjectClass, SceneTracker, TrackState

from synth import BLUE, GREEN, H, RED, W, scene
from test_fixtures_and_carry import BLANK, Scripted, mk


def depth_plane(z=0.6):
    return np.full((H, W), z, np.float32)


class GhostCoverTest(unittest.TestCase):
    """The spot of a hidden brick is not "covered" by a brick of another colour standing on it."""

    def test_two_bricks_swapped_by_a_hand_keep_their_ids(self):
        A, B = ((100, 100), RED), ((300, 100), GREEN)
        tr = SceneTracker(ColorBlobDetector())
        for _ in range(5):
            tr.update(scene(cubes=[A, B]))
        arm = np.zeros((H, W), bool)
        arm[60:140, 60:340] = True  # a hand over both bricks
        for _ in range(8):
            tr.update(scene(occluders=[(60, 60, 340, 140)]), occluders=arm)
        self.assertTrue(all(t.state == TrackState.OCCLUDED for t in tr.tracks))
        # they come back swapped: green where red was, red where green was
        swapped = scene(cubes=[((100, 100), GREEN), ((300, 100), RED)])
        for _ in range(14):
            tr.update(swapped)
        self.assertEqual(sorted(t.key for t in tr.tracks), ["cube:1", "cube:2"])  # no new ids
        red, green = tr.get("cube:1"), tr.get("cube:2")
        self.assertAlmostEqual(red.centroid[0], 300, delta=3)
        self.assertAlmostEqual(green.centroid[0], 100, delta=3)

    def test_a_brick_moved_onto_the_spot_of_a_ghost_of_another_colour_frees_the_ghost(self):
        tr = SceneTracker(ColorBlobDetector())
        for _ in range(5):
            tr.update(scene(cubes=[((100, 100), RED), ((300, 100), GREEN)]))
        arm = np.zeros((H, W), bool)
        arm[60:140, 60:140] = True
        for _ in range(6):
            tr.update(scene(cubes=[((300, 100), GREEN)], occluders=[(60, 60, 140, 140)]), occluders=arm)
        self.assertEqual(tr.get("cube:1").state, TrackState.OCCLUDED)
        # the green brick is put on the red one's old spot and the arm leaves; red shows up far away
        for _ in range(14):
            tr.update(scene(cubes=[((100, 100), GREEN), ((500, 300), RED)]))
        self.assertEqual(sorted(t.key for t in tr.tracks), ["cube:1", "cube:2"])
        self.assertAlmostEqual(tr.get("cube:1").centroid[0], 500, delta=3)

    def test_a_same_colour_brick_on_the_spot_still_covers_the_ghost(self):
        """Two reds: one hidden, the other now sits where it was. Colour cannot tell them apart: stays hidden."""
        tr = SceneTracker(ColorBlobDetector())
        for _ in range(5):
            tr.update(scene(cubes=[((100, 100), RED), ((300, 100), RED)]))
        arm = np.zeros((H, W), bool)
        arm[60:140, 60:140] = True
        for _ in range(6):
            tr.update(scene(cubes=[((300, 100), RED)], occluders=[(60, 60, 140, 140)]), occluders=arm)
        self.assertEqual(tr.get("cube:1").state, TrackState.OCCLUDED)


class MetricSizeTest(unittest.TestCase):
    """With depth, size is compared in real units: a brick carried toward the camera is not "oversized"."""

    def setUp(self):
        self.det = Scripted()
        self.tr = SceneTracker(self.det)
        self.far = mk(ObjectClass.CUBE, 300, 300, 340, 340, 178.0)  # 1600 px at 0.8 m
        self.det.dets = [self.far]
        for i in range(5):
            self.tr.update(BLANK, depth=depth_plane(0.8), t=i * 0.1)
        self.assertEqual(self.tr.get("cube:1").ref_area, 1600.0)

    def test_the_same_brick_three_times_bigger_because_it_is_nearer_is_matched_normally(self):
        near = mk(ObjectClass.CUBE, 285, 285, 365, 365, 178.0)  # 6400 px = 4x, at 0.4 m = half the distance
        self.det.dets = [near]
        for i in range(4):
            self.tr.update(BLANK, depth=depth_plane(0.4), t=1.0 + i * 0.1)
        t = self.tr.get("cube:1")
        self.assertEqual([x.key for x in self.tr.tracks], ["cube:1"])
        self.assertFalse(t.following)  # not an oversized view: the usual match
        self.assertEqual(t.area, 6400.0)

    def test_without_depth_the_same_view_is_oversized_and_followed(self):
        near = mk(ObjectClass.CUBE, 285, 285, 365, 365, 178.0)
        self.det.dets = [near]
        for i in range(4):
            self.tr.update(BLANK, t=1.0 + i * 0.1)
        self.assertTrue(self.tr.get("cube:1").following)
        self.assertEqual([x.key for x in self.tr.tracks], ["cube:1"])  # followed, not ignored, no new id

    def test_a_blob_that_is_big_in_real_size_is_not_matched_even_with_depth(self):
        huge = mk(ObjectClass.CUBE, 285, 285, 365, 365, 178.0)  # 4x the pixels at the SAME distance: really 4x
        self.det.dets = [huge]
        for i in range(4):
            self.tr.update(BLANK, depth=depth_plane(0.8), t=1.0 + i * 0.1)
        t = self.tr.get("cube:1")
        self.assertTrue(t.following)
        self.assertEqual(t.ref_area, 1600.0)


class SpeedAndHoldTest(unittest.TestCase):
    def test_speed_is_measured_between_detections(self):
        det = Scripted()
        tr = SceneTracker(det)
        for i in range(4):
            det.dets = [mk(ObjectClass.CUBE, 300, 300, 340, 340, 178.0)]
            tr.update(BLANK, t=i * 0.1)
        self.assertEqual(tr.get("cube:1").speed, 0.0)
        det.dets = [mk(ObjectClass.CUBE, 310, 300, 350, 340, 178.0)]  # 10 px in 0.1 s
        tr.update(BLANK, t=0.4)
        self.assertAlmostEqual(tr.get("cube:1").speed, 100.0, delta=1)

    def test_a_fast_brick_that_drops_out_leaves_no_trail_but_a_still_one_is_held(self):
        for speed_px, expect_hold in ((2, True), (40, False)):
            det = Scripted()
            tr = SceneTracker(det)
            x = 300
            for i in range(6):
                x += speed_px if i > 2 else 0
                det.dets = [mk(ObjectClass.CUBE, x, 300, x + 40, 340, 178.0)]
                tr.update(BLANK, t=i * 0.1)
            det.dets = []
            tr.update(BLANK, t=0.6)
            t = tr.get("cube:1")
            self.assertEqual((t.state, t.show_last), (TrackState.VISIBLE, expect_hold), speed_px)


if __name__ == "__main__":
    unittest.main()
