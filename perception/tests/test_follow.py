"""The per-frame follower keeps outlines on fast bricks; the downscaled detector agrees with full resolution."""

import dataclasses
import unittest

import cv2
import numpy as np

from perception.app import LiveApp
from perception.tracking import (
    ColorBlobConfig, ColorBlobDetector, FastLocator, FollowConfig, ObjectClass, SceneTracker, TrackState,
)

from synth import BLUE, GREEN, H, RED, W, scene


def tracked(frame_fn, n=6):
    tr = SceneTracker(ColorBlobDetector())
    for _ in range(n):
        tr.update(frame_fn(0))
    return tr


def err(track, x, y):
    return float(np.hypot(track.centroid[0] - x, track.centroid[1] - y))


class FollowerTest(unittest.TestCase):
    def setUp(self):
        self.tr = tracked(lambda k: scene(cubes=[((100, 200), RED)]))
        self.snap = [dataclasses.replace(t) for t in self.tr.tracks]  # what the tracker last published
        self.fl = FastLocator()

    def test_a_fast_brick_is_found_on_every_frame_while_the_tracker_output_stays_stale(self):
        worst_follow, worst_stale = 0.0, 0.0
        for k in range(1, 12):
            x = 100 + 22 * k  # 22 px per frame, a quick arm
            frame = scene(cubes=[((x, 200), RED)])
            out = self.fl.refine(frame, self.snap)
            worst_follow = max(worst_follow, err(out[0], x, 200))
            worst_stale = max(worst_stale, err(self.snap[0], x, 200))
        self.assertLess(worst_follow, 2.0)  # on the brick, every frame
        self.assertGreater(worst_stale, 200)  # the tracker's last output is far behind

    def test_the_outline_is_the_brick_in_this_frame_not_a_smoothed_one(self):
        frame = scene(cubes=[((160, 230), RED)])
        out = self.fl.refine(frame, self.snap)[0]
        ys, xs = np.nonzero(out.mask)
        self.assertEqual((xs.min(), xs.max(), ys.min(), ys.max()), (145, 175, 215, 245))  # exactly the 31 px square
        self.assertAlmostEqual(out.centroid[0], 160, delta=0.6)

    def test_does_not_modify_the_trackers_tracks_and_leaves_other_tracks_alone(self):
        tr = tracked(lambda k: scene(cubes=[((100, 200), RED)], baskets=[((400, 300), (0, 128, 255))]))
        before = [(t.key, t.centroid) for t in tr.tracks]
        out = self.fl.refine(scene(cubes=[((120, 200), RED)], baskets=[((400, 300), (0, 128, 255))]), tr.tracks)
        self.assertEqual([(t.key, t.centroid) for t in tr.tracks], before)  # the tracker's own objects are untouched
        basket = next(t for t in out if t.cls is ObjectClass.BASKET)
        self.assertIs(basket, next(t for t in tr.tracks if t.cls is ObjectClass.BASKET))  # returned as they are
        self.assertAlmostEqual(next(t for t in out if t.cls is ObjectClass.CUBE).centroid[0], 120, delta=1)

    def test_hidden_or_unseen_cubes_are_not_followed(self):
        tr = tracked(lambda k: scene(cubes=[((100, 200), RED)]))
        for _ in range(5):
            tr.update(scene(occluders=[(60, 160, 140, 240)]), occluders=np.pad(np.ones((80, 80), bool), ((160, H - 240), (60, W - 140))))
        t = tr.get("cube:1")
        self.assertEqual(t.state, TrackState.OCCLUDED)
        out = self.fl.refine(scene(cubes=[((300, 200), RED)]), tr.tracks)
        self.assertEqual(out[0].centroid, t.centroid)  # a ghost stays where the tracker keeps it

    def test_a_brief_loss_keeps_the_last_outline_a_long_one_falls_back_to_the_tracker(self):
        self.fl.refine(scene(cubes=[((130, 200), RED)]), self.snap)
        gone = scene()
        for _ in range(FollowConfig().max_misses):
            out = self.fl.refine(gone, self.snap)
            self.assertAlmostEqual(out[0].centroid[0], 130, delta=1)  # kept where it was last found
        out = self.fl.refine(gone, self.snap)
        self.assertEqual(out[0].centroid, self.snap[0].centroid)  # given up: the tracker's view again

    def test_with_two_same_colour_bricks_it_stays_on_the_one_it_follows(self):
        tr = tracked(lambda k: scene(cubes=[((100, 200), RED), ((190, 200), RED)]))
        snap = [dataclasses.replace(t) for t in tr.tracks]
        a = next(t for t in snap if t.centroid[0] < 150)
        for k in range(1, 8):  # A moves right, towards B, which stays put
            out = self.fl.refine(scene(cubes=[((100 + 8 * k, 200), RED), ((190, 200), RED)]), snap)
            fa = next(t for t in out if t.key == a.key)
            self.assertAlmostEqual(fa.centroid[0], 100 + 8 * k, delta=2)

    def test_it_trusts_the_tracker_when_the_tracker_has_a_detection_far_from_where_it_follows(self):
        out = self.fl.refine(scene(cubes=[((100, 200), RED)]), self.snap)
        moved = dataclasses.replace(self.snap[0], centroid=(500.0, 400.0), last_seen=self.snap[0].last_seen + 1,
                                    mask=np.zeros((H, W), bool))
        out = self.fl.refine(scene(cubes=[((500, 400), RED)]), [moved])
        self.assertAlmostEqual(out[0].centroid[0], 500, delta=2)

    def test_edges_and_wrong_sized_blobs(self):
        tr = tracked(lambda k: scene(cubes=[((20, 20), RED)]))
        out = FastLocator().refine(scene(cubes=[((22, 24), RED)]), tr.tracks)  # window clipped by the frame corner
        self.assertAlmostEqual(out[0].centroid[0], 22, delta=1)
        big = scene()
        big[100:400, 50:300] = RED  # a red wall, far bigger than the brick
        out = FastLocator().refine(big, [dataclasses.replace(t) for t in self.snap])
        self.assertEqual(out[0].centroid, self.snap[0].centroid)  # not mistaken for the brick

    def test_forgets_state_of_tracks_that_disappear(self):
        self.fl.refine(scene(cubes=[((100, 200), RED)]), self.snap)
        self.assertIn("cube:1", self.fl._state)
        self.fl.refine(scene(), [])
        self.assertEqual(self.fl._state, {})

    def test_works_for_blue_and_green_as_well(self):
        tr = tracked(lambda k: scene(cubes=[((100, 100), BLUE), ((300, 100), GREEN)]))
        out = FastLocator().refine(scene(cubes=[((120, 110), BLUE), ((290, 90), GREEN)]), tr.tracks)
        pos = sorted((round(t.centroid[0]), round(t.centroid[1])) for t in out)
        self.assertEqual(pos, [(120, 110), (290, 90)])


class LiveAppFollowTest(unittest.TestCase):
    def test_the_app_draws_followed_outlines_and_can_switch_it_off(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            det = ColorBlobDetector()
            tr = SceneTracker(det)
            for _ in range(6):
                tr.update(scene(cubes=[((100, 200), RED)]))
            on = LiveApp(tr, det, None, roi_path=Path(d) / "r.json", out_dir=Path(d))
            off = LiveApp(tr, det, None, roi_path=Path(d) / "r.json", out_dir=Path(d), follow=False)
            frame = scene(cubes=[((180, 200), RED)])
            self.assertAlmostEqual(on.follow_tracks(frame, tr.tracks)[0].centroid[0], 180, delta=1)
            self.assertEqual(off.follow_tracks(frame, tr.tracks)[0].centroid, tr.tracks[0].centroid)
            self.assertGreater(on.follow_ms, 0)


class DownscaledDetectionTest(unittest.TestCase):
    def big_scene(self):
        img = np.full((720, 1280, 3), 255, np.uint8)
        cv2.circle(img, (400, 400), 150, (0, 128, 255), -1)  # an orange bowl
        cv2.rectangle(img, (800, 300), (870, 360), (0, 0, 255), -1)  # a red brick
        cv2.rectangle(img, (900, 500), (960, 550), (255, 0, 0), -1)  # a blue one
        return img

    def test_agrees_with_full_resolution(self):
        img = self.big_scene()
        fast = ColorBlobDetector(ColorBlobConfig(detect_width=640)).detect(img)
        full = ColorBlobDetector(ColorBlobConfig(detect_width=None)).detect(img)
        self.assertEqual(sorted(d.cls.value for d in fast.detections), sorted(d.cls.value for d in full.detections))
        for f in fast.detections:
            g = min((d for d in full.detections if d.cls is f.cls), key=lambda d: np.hypot(d.centroid[0] - f.centroid[0], d.centroid[1] - f.centroid[1]))
            self.assertLess(np.hypot(g.centroid[0] - f.centroid[0], g.centroid[1] - f.centroid[1]), 2.5)
            self.assertAlmostEqual(f.area / g.area, 1.0, delta=0.1)
            self.assertEqual(f.mask.shape, (720, 1280))  # detections are on the full frame
            self.assertGreater(float((f.mask & g.mask).sum()) / float((f.mask | g.mask).sum()), 0.9)
            self.assertTrue(f.mask[int(f.centroid[1]), int(f.centroid[0])])

    def test_small_images_are_not_scaled_and_none_disables_it(self):
        img = scene(cubes=[((100, 100), RED)])  # 640 wide
        a = ColorBlobDetector(ColorBlobConfig(detect_width=640)).detect(img).detections[0]
        b = ColorBlobDetector(ColorBlobConfig(detect_width=None)).detect(img).detections[0]
        self.assertEqual((a.area, a.centroid), (b.area, b.centroid))

    def test_height_map_and_occluders_are_scaled_too(self):
        img = self.big_scene()
        img[100:200, 100:300] = 0  # a dark object: a colour-only occluder
        res = ColorBlobDetector(ColorBlobConfig(detect_width=640)).detect(img, np.zeros((720, 1280), np.float32))
        self.assertEqual(res.occluders.shape, (720, 1280))
        self.assertTrue(res.occluders[150, 200])


if __name__ == "__main__":
    unittest.main()


class DarkBrickTest(unittest.TestCase):
    """A dark brick (shaded side faces, hue drifting in shadow) must be outlined whole."""

    @staticmethod
    def dark_green(h=80, s=200, v=45):
        px = np.uint8([[[h, s, v]]])
        return tuple(int(c) for c in cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0])

    def frame(self, x):
        img = np.full((H, W, 3), 255, np.uint8)
        top = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[78, 210, 105]]]), cv2.COLOR_HSV2BGR)[0, 0])
        img[200:230, x:x + 30] = top  # the lit top face
        img[230:245, x:x + 30] = self.dark_green(67, 200, 45)  # a shaded side face: darker and hue-shifted
        return img

    def test_the_shaded_side_face_is_part_of_the_outline(self):
        det = ColorBlobDetector(ColorBlobConfig(min_value=40))  # (the detector only needs to find it once)
        tr = SceneTracker(det)
        for _ in range(6):
            tr.update(self.frame(100))
        self.assertEqual(len(tr.tracks), 1)
        out = FastLocator().refine(self.frame(130), [dataclasses.replace(t) for t in tr.tracks])[0]
        ys, xs = np.nonzero(out.mask)
        self.assertEqual((int(ys.min()), int(ys.max())), (200, 244))  # top AND the dark side face
        self.assertEqual((int(xs.min()), int(xs.max())), (130, 159))


class ReacquireLostCubeTest(unittest.TestCase):
    """A cube that is lifted, grasped or half hidden must stay in the feed: the follower re-finds it by colour."""

    def setUp(self):
        self.tr = tracked(lambda k: scene(cubes=[((200, 200), RED)]))
        self.t0 = self.tr.get("cube:1")
        arm = np.zeros((H, W), bool)
        arm[160:240, 160:240] = True
        for _ in range(8):  # the hand covers the cube: the tracker reports it hidden (OCCLUDED, not seen)
            self.tr.update(scene(occluders=[(160, 160, 240, 240)]), occluders=arm)
        self.assertEqual(self.tr.get("cube:1").state, TrackState.OCCLUDED)
        self.snap = [dataclasses.replace(t) for t in self.tr.tracks]
        self.fl = FastLocator()

    def frame_with_patch(self, x, y, size=12):
        """The hand (black) with only a few red pixels of the cube showing at its fingertips."""
        img = scene(occluders=[(x - 60, y - 40, x + 20, y + 40)])
        img[y - size // 2: y + size // 2, x + 20: x + 20 + size] = (0, 0, 255)
        return img

    def test_a_few_visible_pixels_keep_the_hidden_cube_in_the_feed(self):
        out = self.fl.refine(self.frame_with_patch(240, 200), self.snap, now=0.0)[0]
        self.assertTrue(out.seen)
        self.assertEqual(out.state, TrackState.VISIBLE)
        self.assertAlmostEqual(out.centroid[0], 266, delta=3)  # on the patch, not at the old spot
        self.assertAlmostEqual(out.centroid[1], 200, delta=3)
        self.assertGreater(int(out.mask.sum()), 40)
        self.assertEqual(self.snap[0].state, TrackState.OCCLUDED)  # the tracker's own track is untouched

    def test_it_follows_the_patch_as_the_hand_carries_the_cube_away(self):
        for k in range(12):
            x = 240 + 25 * k
            out = self.fl.refine(self.frame_with_patch(x, 200 + 6 * k), self.snap, now=k * 0.033)[0]
            self.assertTrue(out.seen)
            self.assertAlmostEqual(out.centroid[0], x + 26, delta=3)
            self.assertAlmostEqual(out.centroid[1], 200 + 6 * k, delta=3)

    def test_the_masked_feed_shows_the_lifted_cube_in_colour(self):
        from perception.tracking import render

        frame = self.frame_with_patch(240, 200)
        out = self.fl.refine(frame, self.snap, now=0.0)
        masked = render(frame, out, None, "black", dilate_px=0, feather_px=0)
        self.assertTrue((masked[200, 266] == frame[200, 266]).all())  # the red pixels survive
        plain = render(frame, self.snap, None, "black", dilate_px=0, feather_px=0)
        self.assertEqual(int(plain[200, 266].max()), 0)  # without re-acquisition they are black: the reported problem

    def test_it_stops_looking_after_reacquire_s(self):
        self.assertTrue(self.fl.refine(self.frame_with_patch(240, 200), self.snap, now=0.0)[0].seen)
        late = self.fl.refine(self.frame_with_patch(240, 200), self.snap, now=FollowConfig().reacquire_s + 0.5)[0]
        self.assertFalse(late.seen)  # the tracker's view again: it has been gone too long to trust a colour match

    def test_a_speck_far_below_the_brick_size_is_noise(self):
        img = scene(occluders=[(160, 160, 240, 240)])
        img[200:203, 250:253] = (0, 0, 255)  # 9 px: under 8 % of the brick
        self.assertFalse(self.fl.refine(img, self.snap, now=0.0)[0].seen)

    def test_it_does_not_take_another_tracked_brick_of_the_same_colour(self):
        tr = tracked(lambda k: scene(cubes=[((200, 200), RED), ((330, 200), RED)]))
        arm = np.zeros((H, W), bool)
        arm[160:240, 160:240] = True
        for _ in range(8):
            tr.update(scene(cubes=[((330, 200), RED)], occluders=[(160, 160, 240, 240)]), occluders=arm)
        snap = [dataclasses.replace(t) for t in tr.tracks]
        hidden = next(t for t in snap if t.state == TrackState.OCCLUDED)
        out = FastLocator().refine(scene(cubes=[((330, 200), RED)], occluders=[(160, 160, 240, 240)]), snap, now=0.0)
        got = next(t for t in out if t.key == hidden.key)
        self.assertFalse(got.seen)  # the only red thing in reach is the other brick, which belongs to another track

    def test_it_does_not_mistake_a_neighbouring_orange_bowl_for_the_red_brick(self):
        img = scene(occluders=[(160, 160, 240, 240)], baskets=[((330, 200), (0, 128, 255))])  # an orange bowl nearby
        self.assertFalse(self.fl.refine(img, self.snap, now=0.0)[0].seen)

    def test_bowls_and_cubes_nowhere_to_be_found_are_returned_as_they_are(self):
        tr = tracked(lambda k: scene(cubes=[((100, 100), RED)], baskets=[((400, 300), (0, 128, 255))]))
        snap = list(tr.tracks)
        out = self.fl.refine(scene(), snap, now=0.0)
        self.assertEqual([t.centroid for t in out], [t.centroid for t in snap])

    def test_when_the_tracker_sees_it_again_the_normal_path_takes_over(self):
        self.fl.refine(self.frame_with_patch(240, 200), self.snap, now=0.0)
        self.assertIn("cube:1", self.fl._lost)
        back = [dataclasses.replace(self.t0, centroid=(264.0, 200.0), seen=True, state=TrackState.VISIBLE, last_seen=self.t0.last_seen + 50)]
        out = self.fl.refine(scene(cubes=[((266, 200), RED)]), back, now=0.2)
        self.assertNotIn("cube:1", self.fl._lost)
        self.assertAlmostEqual(out[0].centroid[0], 266, delta=1.5)
