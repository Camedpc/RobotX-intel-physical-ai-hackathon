import time
import unittest

import cv2
import numpy as np

from perception.safety import GuardRunner, HandGuard, HandGuardConfig
from synth import H, W, scene

SKIN = {"light": (140, 170, 225), "medium": (100, 140, 200), "dark": (40, 65, 110)}


def table():
    # white table, an ORANGE bowl (skin-like chroma, already there at calibration) and a blue cube
    return scene(cubes=[((150, 300), (255, 0, 0))], baskets=[((450, 380), (0, 140, 255))])


def noisy(img, seed):
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.int16) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)


def with_hand(img, cx, cy, bgr=SKIN["medium"], r=45):
    out = img.copy()
    cv2.ellipse(out, (cx, cy), (r, int(r * 1.2)), 0, 0, 360, bgr, -1)
    cv2.rectangle(out, (cx - r // 3, cy), (cx + r // 3, cy + 3 * r), bgr, -1)  # wrist / forearm
    return out


def guard(**kw):
    g = HandGuard(HandGuardConfig(**kw))
    g.calibrate([noisy(table(), i) for i in range(6)])
    return g


class DetectorTests(unittest.TestCase):
    def test_uncalibrated_is_stop(self):
        s = HandGuard().update(table(), 0.0)
        self.assertTrue(s.stop)
        self.assertEqual(s.reason, "not calibrated")

    def test_clear_scene_is_safe_despite_orange_bowl(self):
        g = guard()
        for i in range(10):
            s = g.update(noisy(table(), 100 + i), i / 30)
            self.assertFalse(s.stop)
            self.assertFalse(s.hand)

    def test_hand_stops_in_two_frames_any_tone(self):
        for name, bgr in SKIN.items():
            g = guard()
            s0 = g.update(with_hand(noisy(table(), 1), 320, 250, bgr), 0.0)
            s1 = g.update(with_hand(noisy(table(), 2), 320, 250, bgr), 1 / 30)
            self.assertTrue(s0.hand and not s0.stop, name)  # one frame alone is not enough (debounce)
            self.assertTrue(s1.stop, name)
            x, y, w, h = s1.bbox
            self.assertTrue(x < 320 < x + w and y < 250 < y + h)

    def test_hand_over_the_orange_bowl(self):
        g = guard()
        for k in range(2):
            s = g.update(with_hand(noisy(table(), k), 450, 380), k / 30)
        self.assertTrue(s.stop)

    def test_single_noisy_frame_does_not_stop(self):
        g = guard()
        g.update(with_hand(table(), 320, 250), 0.0)
        s = g.update(noisy(table(), 5), 1 / 30)
        self.assertFalse(s.stop)

    def test_release_is_delayed(self):
        g = guard(clear_s=0.75)
        for k in range(3):
            g.update(with_hand(noisy(table(), k), 320, 250), k / 30)
        s = g.update(noisy(table(), 9), 0.2)  # hand just left
        self.assertTrue(s.stop)
        self.assertEqual(s.reason, "hand (hold-off)")
        self.assertFalse(g.update(noisy(table(), 10), 1.2).stop)  # 1.1 s after the last positive frame

    def test_still_hand_keeps_stopping(self):
        g = guard()
        for k in range(60):
            s = g.update(with_hand(noisy(table(), k), 320, 250), k / 30)
        self.assertTrue(s.stop)  # not motion based

    def test_non_skin_arm_and_thin_wire_ignored(self):
        g = guard()
        img = noisy(table(), 3)
        cv2.rectangle(img, (250, 40), (330, 220), (245, 245, 245), -1)  # white arm
        cv2.line(img, (330, 100), (420, 130), (0, 0, 220), 2)  # red wire
        for k in range(4):
            self.assertFalse(g.update(img, k / 30).stop)

    def test_zone_limits_detection(self):
        zone = ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0))  # left half only
        g = guard(zone=zone)
        for k in range(3):
            self.assertFalse(g.update(with_hand(noisy(table(), k), 520, 200), k / 30).stop)
        g = guard(zone=zone)
        for k in range(3):
            s = g.update(with_hand(noisy(table(), k), 150, 200), k / 30)
        self.assertTrue(s.stop)

    def test_frame_size_change_raises(self):
        g = guard()
        with self.assertRaises(ValueError):
            g.update(cv2.resize(table(), (640, 360)), 0.0)

    def test_fast(self):
        g = guard()
        img = with_hand(table(), 320, 250)
        t0 = time.perf_counter()
        for k in range(50):
            g.update(img, k / 30)
        self.assertLess((time.perf_counter() - t0) / 50, 0.01)  # generous CI bound; ~0.4 ms on a laptop


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


class RunnerTests(unittest.TestCase):
    def make(self, **kw):
        events = []
        r = GuardRunner(HandGuard(), on_stop=lambda why: events.append(("stop", why)),
                        on_clear=lambda: events.append(("clear",)), max_hz=200, **kw)
        r.start()
        self.addCleanup(r.stop)
        return r, events

    def feed(self, r, img, n=1):
        for _ in range(n):
            r.submit(img)
            time.sleep(0.01)

    def test_unsafe_until_calibrated_then_hand_toggles(self):
        r, events = self.make()
        self.assertFalse(r.safe)  # nothing yet
        r.calibrate(5, spacing_s=0.0)
        self.feed(r, noisy(table(), 0), 8)
        self.assertTrue(wait_for(lambda: self.feed(r, noisy(table(), 1)) or r.safe))
        for _ in range(10):
            self.feed(r, with_hand(noisy(table(), 2), 320, 250))
        self.assertTrue(wait_for(lambda: not r.safe))
        self.assertEqual(r.status()[1], "hand")
        self.assertEqual(events[-1][0], "stop")

    def test_stale_camera_is_unsafe(self):
        r, events = self.make(stale_s=0.2)
        r.calibrate(5, spacing_s=0.0)
        self.feed(r, noisy(table(), 0), 8)
        self.assertTrue(wait_for(lambda: self.feed(r, noisy(table(), 1)) or r.safe))
        time.sleep(0.4)  # camera freezes
        self.assertFalse(r.safe)
        self.assertEqual(r.status()[1], "no frames")
        self.assertTrue(wait_for(lambda: events and events[-1][0] == "stop"))

    def test_detector_exception_is_unsafe(self):
        r, _ = self.make()
        r.calibrate(5, spacing_s=0.0)
        self.feed(r, noisy(table(), 0), 8)
        self.assertTrue(wait_for(lambda: self.feed(r, noisy(table(), 1)) or r.safe))
        self.feed(r, cv2.resize(table(), (640, 360)), 3)  # shape no longer matches the reference
        self.assertTrue(wait_for(lambda: not r.safe))
        self.assertIn("guard error", r.status()[1])


if __name__ == "__main__":
    unittest.main()
