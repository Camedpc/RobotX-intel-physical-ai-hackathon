"""The depth table plane is fitted inside the ROI: a wall bigger than the table must not become "the table"."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from perception.app import LiveApp
from perception.app.worker import calibrate
from perception.tracking import ColorBlobConfig, ColorBlobDetector, SceneTracker

H, W = 480, 640
WALL_Z = 1.6
HORIZON = 288  # rows above are wall (60 % of the image), below is the table (40 %)
ROI = ((0.0, 0.62), (1.0, 0.62), (1.0, 1.0), (0.0, 1.0))  # the table, as the user draws it


def table_z(y):
    """Depth of the table at row y: a plane seen at an angle (disparity linear in the row): 0.95 m far, 0.50 m near."""
    d0, d1 = 1 / 0.95, 1 / 0.5
    return 1.0 / (d0 + (y - HORIZON) / (H - HORIZON) * (d1 - d0))


def scene():
    """Colour image and metric depth: wall above, table below, a red brick (3 cm) and an orange bowl (4 cm)."""
    img = np.full((H, W, 3), 235, np.uint8)
    img[:HORIZON] = 120
    depth = np.empty((H, W), np.float32)
    depth[:HORIZON] = WALL_Z
    for y in range(HORIZON, H):
        depth[y] = table_z(y)
    cv2.rectangle(img, (305, 385), (335, 415), (0, 0, 255), -1)
    depth[385:416, 305:336] = table_z(400) - 0.03
    cv2.circle(img, (150, 380), 60, (0, 128, 255), -1)
    bowl = np.zeros((H, W), np.uint8)
    cv2.circle(bowl, (150, 380), 60, 255, -1)
    depth[bowl > 0] = table_z(380) - 0.04
    return img, depth


def tracker(roi=ROI):
    det = ColorBlobDetector(ColorBlobConfig(roi=roi))
    return SceneTracker(det), det


def run(tr, img, depth, n=6):
    for i in range(n):
        tr.update(img, depth=depth, t=i * 0.1)


class TablePlaneInRoiTest(unittest.TestCase):
    def test_without_an_roi_the_bigger_wall_wins_and_everything_is_dropped_as_too_tall(self):
        """The failure seen on the first low-angle view: nothing at all was detected, bowls included."""
        img, depth = scene()
        tr, det = tracker(roi=None)
        tr.calibrate(img, depth)
        self.assertAlmostEqual(float(tr.table.table_depth((H, W))[400, 320]), WALL_Z, delta=0.05)  # the plane is the wall
        run(tr, img, depth)
        self.assertEqual(tr.tracks, [])
        self.assertGreaterEqual(det.rejected_tall, 2)  # and the detector counted what it threw away

    def test_with_the_roi_on_the_table_the_plane_is_the_table_and_objects_are_found(self):
        img, depth = scene()
        tr, det = tracker()
        tr.calibrate(img, depth)
        for y in (300, 400, 470):
            self.assertAlmostEqual(float(tr.table.table_depth((H, W))[y, 320]), table_z(y), delta=0.02)
        run(tr, img, depth)
        self.assertEqual(sorted(t.key for t in tr.tracks), ["basket:1", "cube:1"])
        self.assertEqual(det.rejected_tall, 0)
        h = tr.table.height(depth)
        self.assertAlmostEqual(float(np.nanmedian(h[390:410, 310:330])), 0.03, delta=0.01)  # the brick is 3 cm high

    def test_a_plane_that_fits_too_little_of_the_table_area_is_rejected_with_a_reason(self):
        depth = np.empty((H, W), np.float32)
        depth[:160], depth[160:320], depth[320:] = 0.5, 1.0, 1.6  # three unrelated surfaces, no table
        tr, _ = tracker(roi=None)
        with self.assertRaises(ValueError) as cm:
            tr.calibrate(np.full((H, W, 3), 200, np.uint8), depth)
        self.assertIn("matches only", str(cm.exception))
        self.assertIn("draw the ROI", str(cm.exception))

    def test_the_calibrate_helper_falls_back_to_colour_only_and_leaves_no_stale_plane(self):
        img, depth = scene()
        tr, _ = tracker()
        self.assertIn("colour + depth", calibrate(tr, img, depth))
        self.assertIsNotNone(tr.table)
        bad = np.empty((H, W), np.float32)
        bad[:160], bad[160:320], bad[320:] = 0.5, 1.0, 1.6
        tr.detector.cfg.roi = None
        msg = calibrate(tr, img, bad)
        self.assertIn("colour-only", msg)
        self.assertIn("matches only", msg)
        self.assertIsNone(tr.table)  # the plane from the earlier, good calibration is gone

    def test_inlier_fraction(self):
        img, depth = scene()
        tr, _ = tracker()
        tr.calibrate(img, depth)
        mask = np.zeros((H, W), bool)
        mask[HORIZON:] = True
        self.assertGreater(tr.table.inlier_fraction(depth, mask), 0.9)
        self.assertLess(tr.table.inlier_fraction(depth, ~mask), 0.1)  # the wall is nowhere near this plane


class HeightGateFailSafeTest(unittest.TestCase):
    """Whatever the camera pose, a wrong table plane must not mean "nothing is ever detected"."""

    def test_when_everything_is_dropped_as_too_tall_the_heights_are_switched_off_and_objects_appear(self):
        img, depth = scene()
        tr, det = tracker(roi=None)  # the wall wins the plane fit: every object looks a metre too tall
        tr.calibrate(img, depth)
        events = []
        for i in range(14):
            tr.update(img, depth=depth, t=i * 0.1)
            events += [e for e in tr.events if e["kind"] == "DEPTH-OFF"]
            if i < 7:
                self.assertEqual(tr.tracks, [])  # patience: not at once
        self.assertEqual(len(events), 1)
        self.assertIn("table plane is wrong", events[0]["info"])
        self.assertEqual(sorted(t.key for t in tr.tracks), ["basket:1", "cube:1"])  # colour-only detection took over

    def test_a_good_plane_never_trips_it_even_with_nothing_on_the_table(self):
        img, depth = scene()
        tr, det = tracker()
        tr.calibrate(img, depth)
        empty = np.full((H, W, 3), 235, np.uint8)
        for i in range(30):
            tr.update(empty, depth=depth, t=i * 0.1)
        self.assertTrue(tr._height_gate)

    def test_one_tall_blob_alone_for_a_long_time_does_not_count_when_nothing_was_rejected_for_height(self):
        img, depth = scene()
        tr, _ = tracker()
        tr.calibrate(img, depth)
        run(tr, img, depth, 20)  # objects accepted normally
        self.assertTrue(tr._height_gate)
        self.assertEqual(tr._all_rejected, 0)

    def test_calibrating_again_turns_the_heights_back_on(self):
        img, depth = scene()
        tr, det = tracker(roi=None)
        tr.calibrate(img, depth)
        run(tr, img, depth, 12)
        self.assertFalse(tr._height_gate)
        det.cfg.roi = ROI  # the user draws the ROI and calibrates again
        tr.calibrate(img, depth)
        self.assertTrue(tr._height_gate)
        tr.reset()
        run(tr, img, depth, 6)
        self.assertEqual(sorted(t.key for t in tr.tracks), ["basket:1", "cube:1"])
        self.assertEqual(det.rejected_tall, 0)


class DistantPlaneTest(unittest.TestCase):
    def noisy_far_table(self, sigma_at_1m=0.03):
        """A table seen at a grazing angle runs from 0.8 m to 2.5 m; stereo noise grows with distance squared."""
        rng = np.random.default_rng(3)
        d0, d1 = 1 / 0.8, 1 / 2.5
        v = np.linspace(0, 1, H)[:, None]
        z = (1.0 / (d0 + v * (d1 - d0))) * np.ones((1, W))
        return z, (z + rng.normal(0, 1, z.shape) * sigma_at_1m * z**2).astype(np.float32)

    def test_a_good_plane_is_accepted_when_depth_noise_grows_with_distance(self):
        from perception.tracking import TablePlane

        z, noisy = self.noisy_far_table()
        plane = TablePlane.fit(noisy)
        self.assertLess(float(np.median(np.abs(plane.table_depth((H, W)) - z))), 0.02)
        self.assertGreater(plane.inlier_fraction(noisy), 0.6)  # a fixed 2 cm tolerance would give ~0.36

    def test_calibration_does_not_fall_back_to_colour_only_just_because_the_view_is_far_and_noisy(self):
        _, noisy = self.noisy_far_table()
        tr, _ = tracker(roi=None)
        tr.calibrate(np.full((H, W, 3), 200, np.uint8), noisy)  # must not raise "matches only N %"
        self.assertIsNotNone(tr.table)


class LiveAppTableTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.img, self.depth = scene()
        self.tr, self.det = tracker(roi=None)
        self.app = LiveApp(self.tr, self.det, None, roi_path=self.dir / "roi.json", out_dir=self.dir / "rec")
        self.app._latest = (self.img, self.depth)
        self.app.compose(self.img, self.tr.tracks)

    def test_drawing_the_roi_fits_the_table_plane_again_from_the_calibration_frame(self):
        self.app.press("calibrate")  # no ROI yet: the wall wins
        self.assertAlmostEqual(float(self.tr.table.table_depth((H, W))[400, 320]), WALL_Z, delta=0.05)
        self.app.on_key(ord("o"))
        self.app.roi_pts = [(int(x * W), int(y * H)) for x, y in ROI]
        self.app.roi_finish()
        self.assertAlmostEqual(float(self.tr.table.table_depth((H, W))[400, 320]), table_z(400), delta=0.02)
        self.assertIn("table plane fitted again", self.app._toast[0])
        run(self.tr, self.img, self.depth)
        self.assertEqual(sorted(t.key for t in self.tr.tracks), ["basket:1", "cube:1"])

    def test_clearing_the_roi_without_a_calibration_does_nothing_special(self):
        self.det.cfg.roi = ROI
        self.app.roi_clear()  # no calibration frame yet: must not fail
        self.assertIsNone(self.det.cfg.roi)

    def test_a_warning_is_shown_when_objects_are_dropped_as_too_tall(self):
        self.app.press("calibrate")  # wall plane
        run(self.tr, self.img, self.depth)
        self.assertGreaterEqual(self.det.rejected_tall, 2)
        shown, _ = self.app.compose(self.img, self.tr.tracks)
        self.det.rejected_tall = 0
        clean, _ = self.app.compose(self.img, self.tr.tracks)
        self.assertFalse(np.array_equal(shown, clean))  # the banner is on the first one only


if __name__ == "__main__":
    unittest.main()
