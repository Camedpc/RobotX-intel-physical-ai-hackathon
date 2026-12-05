"""Regression tests for the problems found in the first real D415 footage (see NOTES-footage-*.md)."""

import unittest

import cv2
import numpy as np

from perception.tracking import ColorBlobConfig, ColorBlobDetector, ObjectClass, SceneTracker, TrackState
from perception.tracking.table import TablePlane

from synth import H, RED, W, run, scene

LAVENDER = (176, 128, 133)  # BGR, ~ H123 S70 V176 (pale, cool)
SKIN = (54, 71, 111)  # BGR, ~ H9 S131 V111 (warm, moderately saturated)
YELLOW_BOTTLE = (0, 200, 255)  # ~ H23
ORANGE_BOWL = (0, 60, 255)  # ~ H7
RED_TOUCHING = (10, 0, 255)  # ~ H179, only ~8 hue units from the orange bowl
CYAN_BOWL = (255, 200, 0)  # ~ H96
BLUE_BRICK_ON_CYAN = (255, 185, 0)  # ~ H98: same colour to within 2 hue units


def disc(img, centre, colour, r=70):
    cv2.circle(img, centre, r, colour, -1)
    return img


def square(img, centre, colour, half=15):
    cx, cy = centre
    cv2.rectangle(img, (cx - half, cy - half), (cx + half, cy + half), colour, -1)
    return img


def blank():
    return np.full((H, W, 3), 255, np.uint8)


def classes(dets):
    return sorted(d.cls.value for d in dets)


def synthetic_depth(shape=(H, W), objects=()):
    """Tilted table plane (disparity linear in pixels) with boxes `(x0, y0, x1, y1, height_m)` on it."""
    h, w = shape
    u = (np.arange(w) / w)[None, :]
    v = (np.arange(h) / h)[:, None]
    z = (1.0 / (1.0 + 0.3 * u - 0.2 * v)).astype(np.float32)
    z = np.broadcast_to(z, shape).copy()
    for x0, y0, x1, y1, height in objects:
        z[y0:y1, x0:x1] -= height
    return z


class DetectorClutterTest(unittest.TestCase):
    def test_pale_cool_bowl_is_a_basket_but_skin_coloured_blob_is_not(self):
        det = ColorBlobDetector()
        self.assertEqual(classes(det.detect(disc(blank(), (300, 240), LAVENDER)).detections), ["basket"])
        self.assertEqual(det.detect(disc(blank(), (300, 240), SKIN)).detections, [])

    def test_hue_whitelist_rejects_yellow_clutter_only_when_configured(self):
        img = square(blank(), (100, 100), YELLOW_BOTTLE)
        self.assertEqual(classes(ColorBlobDetector().detect(img).detections), ["cube"])
        self.assertEqual(ColorBlobDetector(ColorBlobConfig.hackathon()).detect(img).detections, [])

    def test_hackathon_preset_keeps_the_real_brick_colours(self):
        brick_blue, brick_green = (255, 170, 0), (80, 128, 0)  # BGR, ~ H100 and H79 like the real bricks
        img = scene(cubes=[((100, 100), RED), ((200, 100), brick_blue), ((300, 100), brick_green)])
        self.assertEqual(classes(ColorBlobDetector(ColorBlobConfig.hackathon()).detect(img).detections), ["cube"] * 3)

    def test_roi_excludes_objects_outside_the_workspace(self):
        img = scene(cubes=[((100, 100), RED), ((500, 300), RED)])
        cfg = ColorBlobConfig(roi=((0.4, 0.4), (1.0, 0.4), (1.0, 1.0), (0.4, 1.0)))  # right-bottom area
        dets = ColorBlobDetector(cfg).detect(img).detections
        self.assertEqual(len(dets), 1)
        self.assertAlmostEqual(dets[0].centroid[0], 500, delta=2)

    def test_thin_sliver_is_not_a_cube(self):
        img = blank()
        cv2.rectangle(img, (100, 100), (160, 105), RED, -1)  # like a specular rim highlight
        self.assertEqual(ColorBlobDetector().detect(img).detections, [])

    def test_brick_touching_a_bowl_of_nearly_the_same_hue_is_still_found(self):
        img = disc(blank(), (300, 240), ORANGE_BOWL)
        square(img, (300 + 70 + 5, 240), RED_TOUCHING)  # overlaps the bowl's rim
        self.assertEqual(classes(ColorBlobDetector().detect(img).detections), ["basket", "cube"])


class DepthTest(unittest.TestCase):
    def test_table_plane_fit_recovers_heights(self):
        depth = synthetic_depth(objects=[(100, 100, 160, 160, 0.03), (300, 200, 400, 300, 0.15)])
        depth[0:30, 0:30] = 0  # holes are never trusted
        plane = TablePlane.fit(depth)
        height = plane.height(depth)
        self.assertAlmostEqual(float(np.nanmedian(height[100:160, 100:160])), 0.03, delta=0.004)
        self.assertAlmostEqual(float(np.nanmedian(height[200:300, 300:400])), 0.15, delta=0.004)
        self.assertAlmostEqual(float(np.nanmedian(height[400:450, 500:600])), 0.0, delta=0.004)
        self.assertTrue(np.isnan(height[10, 10]))

    def test_a_lifted_cube_is_still_a_cube_but_something_person_sized_is_not(self):
        img = square(blank(), (100, 100), RED)
        det = ColorBlobDetector()
        low = np.zeros((H, W), np.float32)
        low[85:116, 85:116] = 0.03  # brick height
        lifted = low * 5  # 15 cm up in a gripper: the cube the VLA is manipulating must not be dropped
        towering = low * 40  # 1.2 m: not a cube
        self.assertEqual(classes(det.detect(img, low).detections), ["cube"])
        self.assertEqual(classes(det.detect(img, lifted).detections), ["cube"])
        self.assertEqual(det.detect(img, towering).detections, [])
        # missing depth (NaN) never rejects
        self.assertEqual(classes(det.detect(img, np.full((H, W), np.nan, np.float32)).detections), ["cube"])

    def test_blue_brick_in_cyan_bowl_is_found_only_through_the_depth_bump(self):
        img = disc(blank(), (300, 240), CYAN_BOWL)
        square(img, (300, 240), BLUE_BRICK_ON_CYAN, half=20)
        height = np.zeros((H, W), np.float32)
        height[220:261, 280:321] = 0.03  # brick sits 3 cm above the bowl floor
        det = ColorBlobDetector()
        self.assertEqual(classes(det.detect(img).detections), ["basket"])  # colour alone cannot tell
        found = det.detect(img, height).detections
        self.assertEqual(classes(found), ["basket", "cube"])

    def test_tracker_uses_calibrated_depth_to_see_a_white_hand_over_a_brick(self):
        cube = ((100, 100), RED)
        tr = SceneTracker(ColorBlobDetector())
        flat = synthetic_depth()
        base = scene(cubes=[cube])
        tr.calibrate(base, flat)
        with_brick = synthetic_depth(objects=[(85, 85, 116, 116, 0.03)])
        for _ in range(5):
            tr.update(base, with_brick)
        self.assertEqual(tr.get("cube:1").state, TrackState.VISIBLE)
        # A *white* (not dark) hand 12 cm above the table hides the brick.
        hand_img = scene(whites=[(60, 60, 140, 140)])
        hand_depth = synthetic_depth(objects=[(60, 60, 140, 140, 0.12)])
        for _ in range(15):
            tr.update(hand_img, hand_depth)
        self.assertEqual(tr.get("cube:1").state, TrackState.OCCLUDED)
        # Hand leaves, brick still there.
        for _ in range(5):
            tr.update(base, with_brick)
        self.assertEqual(tr.get("cube:1").state, TrackState.VISIBLE)

    def test_permanent_tall_clutter_beside_a_brick_does_not_pin_it_as_occluded(self):
        clutter = (108, 60, 200, 140)  # bottle-like: tall, next to the brick, always there
        cube = ((100, 100), RED)
        img = scene(cubes=[cube], whites=[clutter])
        depth = synthetic_depth(objects=[(85, 85, 116, 116, 0.03), (108, 60, 200, 140, 0.15)])
        tr = SceneTracker(ColorBlobDetector())
        tr.calibrate(img, depth)
        for _ in range(5):
            tr.update(img, depth)
        self.assertEqual(tr.get("cube:1").state, TrackState.VISIBLE)
        # brick taken away, clutter stays
        img2 = scene(whites=[clutter])
        depth2 = synthetic_depth(objects=[(108, 60, 200, 140, 0.15)])
        for _ in range(10):
            tr.update(img2, depth2)
        self.assertEqual(tr.get("cube:1").state, TrackState.MOVED_UNSEEN)


class StaticClutterTest(unittest.TestCase):
    CLUTTER = (104, 60, 180, 140)  # dark case overlapping the brick's right edge, always there

    def scene(self, with_cube=True):
        return scene(cubes=[((100, 100), RED)] if with_cube else [], occluders=[self.CLUTTER])

    def removed_state(self, calibrate):
        tr = SceneTracker(ColorBlobDetector())
        if calibrate:
            tr.calibrate(self.scene())
        run(tr, self.scene(), 5)
        run(tr, self.scene(with_cube=False), 12)
        return tr.get("cube:1").state

    def test_without_calibration_dark_clutter_pins_a_removed_brick_as_occluded(self):
        self.assertEqual(self.removed_state(calibrate=False), TrackState.OCCLUDED)

    def test_calibration_makes_the_brick_count_as_gone(self):
        self.assertEqual(self.removed_state(calibrate=True), TrackState.MOVED_UNSEEN)


class OversizedBlobTest(unittest.TestCase):
    """A hand holding a brick up to the camera looks several times bigger than the brick."""

    BRICKS = [((100, 100), RED), ((160, 100), RED)]

    def with_blob(self, cx, cy, half=28):
        """Both bricks stay on the table; a 56 px red blob (3.3x a brick's area) is added."""
        return square(scene(cubes=self.BRICKS), (cx, cy), RED, half=half)

    def test_oversized_blob_next_to_a_hidden_brick_is_that_brick_carried_and_nothing_new_is_spawned(self):
        tr = SceneTracker(ColorBlobDetector())
        run(tr, scene(cubes=[((100, 100), RED)]), 5)
        ref_area = tr.get("cube:1").ref_area
        # The brick is hidden under an arm; a 56 px red blob (3.3x its area) sits 50 px away: the brick, lifted
        # toward the camera. It is followed (not ignored) and no brand-new brick is issued.
        hidden = square(blank(), (100, 152), RED, half=28)
        cv2.rectangle(hidden, (60, 60), (140, 118), (0, 0, 0), -1)
        run(tr, hidden, 12)
        t = tr.get("cube:1")
        self.assertEqual((t.state, t.seen, t.following), (TrackState.VISIBLE, True, True))
        self.assertAlmostEqual(t.centroid[1], 152, delta=2)  # the outline is on the blob
        self.assertEqual([x.key for x in tr.tracks], ["cube:1"])  # and no new brick
        self.assertEqual(t.ref_area, ref_area)  # its usual size is not rewritten by the big view
        self.assertTrue(any(e["kind"] == "FOLLOW" for e in tr.events) or t.following)

    def test_the_followed_brick_goes_back_to_normal_when_it_is_normal_sized_again(self):
        tr = SceneTracker(ColorBlobDetector())
        run(tr, scene(cubes=[((100, 100), RED)]), 5)
        hidden = square(blank(), (100, 152), RED, half=28)
        cv2.rectangle(hidden, (60, 60), (140, 118), (0, 0, 0), -1)
        run(tr, hidden, 4)
        self.assertTrue(tr.get("cube:1").following)
        run(tr, scene(cubes=[((120, 170), RED)]), 4)  # put down: back to its usual size
        t = tr.get("cube:1")
        self.assertEqual((t.following, t.seen, [x.key for x in tr.tracks]), (False, True, ["cube:1"]))

    def test_oversized_blob_carried_away_is_never_promoted_to_a_new_brick(self):
        tr = SceneTracker(ColorBlobDetector())
        run(tr, scene(cubes=self.BRICKS), 5)
        for y in range(180, 330, 10):  # leaves the neighbourhood of both bricks while moving slowly
            tr.update(self.with_blob(130, y))
        self.assertEqual(sorted(t.key for t in tr.tracks), ["cube:1", "cube:2"])
        self.assertTrue(all(t.state == TrackState.VISIBLE for t in tr.tracks))


class HeldIdsTest(unittest.TestCase):
    def test_new_detection_waits_for_a_same_colour_brick_that_is_about_to_be_declared_gone(self):
        """Both reds hidden by the arm; arm leaves; one is back in place, the other reappears elsewhere.
        The elsewhere-brick must get the id of the one missing from its spot, not a new id."""
        A, B = ((100, 100), RED), ((160, 100), RED)
        tr = SceneTracker(ColorBlobDetector())
        run(tr, scene(cubes=[A, B]), 5)
        run(tr, scene(occluders=[(60, 60, 200, 140)]), 10)
        run(tr, scene(cubes=[A, ((450, 330), RED)]), 12)
        ids = sorted(t.key for t in tr.tracks)
        self.assertEqual(ids, ["cube:1", "cube:2"])
        self.assertAlmostEqual(tr.get("cube:1").centroid[0], 100, delta=2)
        self.assertAlmostEqual(tr.get("cube:2").centroid[0], 450, delta=2)


if __name__ == "__main__":
    unittest.main()
