import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from perception.safety import GuardRunner, YoloHandConfig, YoloHandGuard, make_guard
from perception.safety.yolo_hand import DEFAULT_MODEL, pick_device

FIX = Path(__file__).parent / "fixtures"
try:
    import openvino  # noqa: F401
    HAVE_MODEL = DEFAULT_MODEL.exists()
except ImportError:
    HAVE_MODEL = False


def fake_output(boxes, n=8400, size=640):
    """A YOLO-style (1, 5, N) tensor with the given (cx, cy, w, h, score) boxes in letterboxed 640 coordinates."""
    out = np.zeros((1, 5, n), np.float32)
    for i, b in enumerate(boxes):
        out[0, :, i] = b
    return out


def fake_guard(boxes, **cfg):
    return YoloHandGuard(YoloHandConfig(**cfg), infer=lambda x: fake_output(boxes))


class DecodeTests(unittest.TestCase):
    def test_letterbox_mapping_1280x720(self):
        # 1280x720 -> scale 0.5, 640x360 content padded 140 px top/bottom. Box centre (320, 320), 100x80 in model space.
        g = fake_guard([(320, 320, 100, 80, 0.9)])
        (x0, y0, x1, y1, sc), = g.detect(np.zeros((720, 1280, 3), np.uint8))
        self.assertAlmostEqual(x0, 540, delta=1)  # (320 - 50) / 0.5
        self.assertAlmostEqual(x1, 740, delta=1)
        self.assertAlmostEqual(y0, 280, delta=1)  # ((320 - 40) - 140) / 0.5
        self.assertAlmostEqual(y1, 440, delta=1)  # ((320 + 40) - 140) / 0.5
        self.assertAlmostEqual(sc, 0.9, places=3)

    def test_low_score_and_tiny_boxes_dropped(self):
        g = fake_guard([(320, 320, 100, 80, 0.3), (100, 300, 4, 4, 0.9)])
        self.assertEqual(g.detect(np.zeros((480, 640, 3), np.uint8)), [])

    def test_nms_merges_duplicates(self):
        g = fake_guard([(320, 320, 100, 80, 0.9), (322, 321, 100, 80, 0.8), (500, 200, 60, 60, 0.7)])
        self.assertEqual(len(g.detect(np.zeros((480, 640, 3), np.uint8))), 2)

    def test_pick_device_order(self):
        self.assertEqual(pick_device(["CPU", "GPU.0", "NPU"], ("NPU", "GPU", "CPU")), ["NPU", "GPU.0", "CPU"])
        self.assertEqual(pick_device(["CPU"], ("NPU", "GPU", "CPU")), ["CPU"])
        self.assertEqual(pick_device(["CPU", "NPU"], ("NPU", "GPU", "CPU"), forced="CPU"), ["CPU"])


class LogicTests(unittest.TestCase):
    IMG = np.zeros((480, 640, 3), np.uint8)

    def test_two_frames_to_stop_and_delayed_release(self):
        hand = [(320, 240, 100, 100, 0.9)]
        boxes = {"v": hand}
        g = YoloHandGuard(YoloHandConfig(clear_s=0.75), infer=lambda x: fake_output(boxes["v"]))
        self.assertFalse(g.update(self.IMG, 0.0).stop)  # one frame: debounce
        s = g.update(self.IMG, 0.05)
        self.assertTrue(s.stop and s.reason == "hand" and s.score > 0.89 and s.bbox)
        boxes["v"] = []
        s = g.update(self.IMG, 0.3)
        self.assertTrue(s.stop and s.reason == "hand (hold-off)")
        self.assertFalse(g.update(self.IMG, 1.0).stop)

    def test_no_hand_is_safe(self):
        g = fake_guard([])
        for k in range(5):
            self.assertFalse(g.update(self.IMG, k / 10).stop)

    def test_zone(self):
        left = ((0.0, 0.0), (0.4, 0.0), (0.4, 1.0), (0.0, 1.0))
        far = fake_guard([(500, 320, 80, 80, 0.9)], zone=left)  # box on the right side, outside the zone
        for k in range(3):
            self.assertFalse(far.update(self.IMG, k / 10).stop)
        near = fake_guard([(150, 320, 80, 80, 0.9)], zone=left)
        for k in range(3):
            s = near.update(self.IMG, k / 10)
        self.assertTrue(s.stop)
        edge = fake_guard([(190, 320, 80, 80, 0.9)], zone=left)  # box reaches into the zone (x up to ~0.4 of width)
        for k in range(3):
            s = edge.update(self.IMG, k / 10)
        self.assertTrue(s.stop)

    def test_runner_accepts_yolo_guard_and_fails_safe(self):
        boxes = {"v": []}
        g = YoloHandGuard(YoloHandConfig(), infer=lambda x: fake_output(boxes["v"]))
        r = GuardRunner(g, max_hz=200)
        r.start()
        self.addCleanup(r.stop)
        self.assertFalse(r.safe)  # nothing received yet
        for _ in range(10):
            r.submit(self.IMG)
            time.sleep(0.01)
        end = time.time() + 2
        while not r.safe and time.time() < end:
            r.submit(self.IMG)
            time.sleep(0.01)
        self.assertTrue(r.safe)  # no calibration needed
        boxes["v"] = [(320, 240, 100, 100, 0.9)]
        end = time.time() + 2
        while r.safe and time.time() < end:
            r.submit(self.IMG)
            time.sleep(0.01)
        self.assertFalse(r.safe)

    def test_inference_exception_is_unsafe(self):
        def boom(x):
            raise RuntimeError("device lost")

        r = GuardRunner(YoloHandGuard(YoloHandConfig(), infer=boom), max_hz=200)
        r.start()
        self.addCleanup(r.stop)
        for _ in range(10):
            r.submit(np.zeros((480, 640, 3), np.uint8))
            time.sleep(0.01)
        self.assertFalse(r.safe)
        self.assertIn("guard error", r.status()[1])

    def test_missing_model_raises(self):
        if not HAVE_MODEL:
            self.skipTest("openvino or model not available")
        with self.assertRaises(FileNotFoundError):
            YoloHandGuard(YoloHandConfig(model_path="/nonexistent/model.xml"))

    def test_make_guard(self):
        self.assertEqual(type(make_guard("colour")).__name__, "HandGuard")
        with self.assertRaises(ValueError):
            make_guard("nope")


@unittest.skipUnless(HAVE_MODEL, "needs openvino and perception/models/hand_yolov8n_ft1.xml")
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hands = cv2.imread(str(FIX / "hands_rec3500_640x360.jpg"))  # held-out frame: two real hands, a red brick
        cls.robot = cv2.imread(str(FIX / "robot_only_ep025_f70.jpg"))  # held-out episode: only the robot arm, no hands
        cls.guard = YoloHandGuard(YoloHandConfig(device="CPU"))

    def test_two_real_hands_stop(self):
        self.guard.reset()
        self.guard.update(self.hands, 0.0)
        s = self.guard.update(self.hands, 0.05)
        self.assertTrue(s.stop)
        self.assertGreaterEqual(len(s.boxes), 2)  # both hands

    def test_robot_arm_is_not_a_hand(self):
        self.guard.reset()
        for k in range(5):
            s = self.guard.update(self.robot, k / 30)
            self.assertFalse(s.hand, f"robot reported as hand with score {s.score:.2f}")
            self.assertFalse(s.stop)

    def test_inference_time(self):
        t0 = time.perf_counter()
        for _ in range(10):
            self.guard.update(self.hands, 0.0)
        self.assertLess((time.perf_counter() - t0) / 10, 0.25)  # generous; ~11 ms on an Apple-silicon CPU


if __name__ == "__main__":
    unittest.main()
