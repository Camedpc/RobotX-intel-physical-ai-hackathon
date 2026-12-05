"""A partly hidden brick drops in and out of detection: its state must not flip on every dropout (debounced
OCCLUDED), a carried brick must still keep its id during the delay, and the masked view must not blink."""

import unittest

import numpy as np

from perception.tracking import ColorBlobDetector, SceneTracker, TrackerConfig, TrackState, render
from perception.tracking.tracker import ClassConfig

from synth import H, RED, W, scene

BRICK = ((200, 200), RED)
COVER = (160, 160, 240, 240)


def cover_mask(rect=COVER):
    m = np.zeros((H, W), bool)
    x0, y0, x1, y1 = rect
    m[y0:y1, x0:x1] = True
    return m


class Clock:
    def __init__(self):
        self.t = 0.0

    def step(self, tr, img, dt=0.1, **kw):
        self.t += dt
        return tr.update(img, t=self.t, **kw)


class OccludedDebounceTest(unittest.TestCase):
    def setUp(self):
        self.tr = SceneTracker(ColorBlobDetector())
        self.clk = Clock()
        self.visible = scene(cubes=[BRICK])
        self.covered = scene(occluders=[COVER])
        for _ in range(5):
            self.clk.step(self.tr, self.visible)
        self.state = lambda: self.tr.get("cube:1").state

    def states_over(self, frames):
        out = []
        for img, kw in frames:
            self.clk.step(self.tr, img, **kw)
            out.append((self.state().value, self.tr.get("cube:1").seen))
        return out

    def test_short_dropouts_under_a_partly_hidden_brick_do_not_flap(self):
        cov = dict(occluders=cover_mask())
        pattern = [(self.covered, cov), (self.covered, cov), (self.visible, {}),  # 2 dropouts, back
                   (self.covered, cov), (self.visible, {}),  # 1 dropout, back
                   (self.covered, cov), (self.covered, cov), (self.visible, {})]
        events = []
        for img, kw in pattern:
            self.clk.step(self.tr, img, **kw)
            events += [e for e in self.tr.events if e["kind"] == "STATE"]
        self.assertEqual(events, [])
        self.assertEqual(self.state(), TrackState.VISIBLE)

    def test_a_real_occlusion_is_declared_after_three_covered_updates_and_ends_at_once(self):
        cov = dict(occluders=cover_mask())
        got = self.states_over([(self.covered, cov)] * 4)
        self.assertEqual([s for s, _ in got], ["visible", "visible", "occluded", "occluded"])
        self.assertTrue(not any(seen for _, seen in got))
        self.assertEqual(self.states_over([(self.visible, {})]), [("visible", True)])  # one detection is enough

    def test_the_delay_is_configurable_and_one_gives_the_old_instant_behaviour(self):
        tr = SceneTracker(ColorBlobDetector(), TrackerConfig(cube=ClassConfig(gate_frac=0.02, gate_size_mult=1.8, occlude_frames=1)))
        clk = Clock()
        for _ in range(5):
            clk.step(tr, self.visible)
        clk.step(tr, self.covered, occluders=cover_mask())
        self.assertEqual(tr.get("cube:1").state, TrackState.OCCLUDED)

    def test_a_brick_carried_off_by_the_arm_keeps_its_id_even_inside_the_delay(self):
        """The arm covers the brick and the brick shows up touching the arm at the same moment: the track is
        still VISIBLE-but-covered (inside the debounce), and must be claimable all the same."""
        arm = np.zeros((H, W), bool)
        arm[160:240, 160:420] = True
        carried = scene(cubes=[((434, 200), RED)], occluders=[(160, 160, 420, 240)])
        for _ in range(8):
            self.clk.step(self.tr, carried, occluders=arm)
        self.assertEqual([t.key for t in self.tr.tracks], ["cube:1"])
        self.assertTrue(self.tr.get("cube:1").seen)
        self.assertAlmostEqual(self.tr.get("cube:1").centroid[0], 434, delta=3)

    def test_a_same_colour_brick_in_the_open_is_still_new_during_the_delay(self):
        arm = cover_mask()
        elsewhere = scene(cubes=[((520, 400), RED)], occluders=[COVER])
        for _ in range(8):
            self.clk.step(self.tr, elsewhere, occluders=arm)
        self.assertEqual([t.key for t in self.tr.tracks], ["cube:1", "cube:2"])


class MaskedViewHoldTest(unittest.TestCase):
    def setUp(self):
        self.img = scene(cubes=[BRICK])
        self.empty = scene()
        self.clk = Clock()

    def masked_pixel_is_colour(self, tr):
        out = render(self.img, tr.tracks, ["cube:1"], "black", dilate_px=0, feather_px=0)
        return bool((out[200, 200] == self.img[200, 200]).all())

    def make(self, **cfg):
        tr = SceneTracker(ColorBlobDetector(), TrackerConfig(**cfg))
        for _ in range(5):
            self.clk.step(tr, self.img)
        return tr

    def test_a_brief_dropout_keeps_the_brick_in_colour(self):
        tr = self.make()
        self.assertTrue(self.masked_pixel_is_colour(tr))
        self.clk.step(tr, self.empty)  # not detected, spot visible and empty: still VISIBLE for a few updates
        t = tr.get("cube:1")
        self.assertEqual((t.state, t.seen, t.show_last), (TrackState.VISIBLE, False, True))
        self.assertTrue(self.masked_pixel_is_colour(tr))

    def test_the_hold_ends_after_hold_s(self):
        tr = self.make(hold_s=0.25)
        for _ in range(2):
            self.clk.step(tr, self.empty)
        self.assertTrue(tr.get("cube:1").show_last)  # 0.2 s since it was last seen
        self.clk.step(tr, self.empty)
        t = tr.get("cube:1")
        self.assertEqual(t.state, TrackState.VISIBLE)
        self.assertFalse(t.show_last)  # 0.3 s: too long
        self.assertFalse(self.masked_pixel_is_colour(tr))

    def test_hold_can_be_switched_off(self):
        tr = self.make(hold_s=0.0)
        self.clk.step(tr, self.empty)
        self.assertFalse(tr.get("cube:1").show_last)
        self.assertFalse(self.masked_pixel_is_colour(tr))

    def test_a_brick_that_really_left_is_not_painted_at_its_old_spot(self):
        tr = self.make()
        for _ in range(8):
            self.clk.step(tr, self.empty)  # gone: MOVED_UNSEEN
        self.assertEqual(tr.get("cube:1").state, TrackState.MOVED_UNSEEN)
        self.assertFalse(self.masked_pixel_is_colour(tr))

    def test_a_confirmed_occlusion_is_not_painted(self):
        tr = self.make()
        for _ in range(4):
            self.clk.step(tr, scene(occluders=[COVER]), occluders=cover_mask())
        self.assertEqual(tr.get("cube:1").state, TrackState.OCCLUDED)
        self.assertFalse(tr.get("cube:1").show_last)

    def test_a_hidden_by_the_user_brick_stays_out_even_while_held(self):
        tr = self.make()
        self.clk.step(tr, self.empty)
        out = render(self.img, tr.tracks, None, "black", dilate_px=0, feather_px=0, hide=["cube:1"])
        self.assertEqual(int(out[200, 200].max()), 0)


if __name__ == "__main__":
    unittest.main()
