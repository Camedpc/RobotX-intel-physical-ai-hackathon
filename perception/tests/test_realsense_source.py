"""RealSenseSource logic against a fake pyrealsense2 (no camera, no root needed).

This checks our sequencing and unit conversion only. It cannot prove the real driver
behaves; use `scripts/camera_selftest.py` and `track_demo.py realsense` for that.
"""

import sys
import types
import unittest
from unittest import mock

import numpy as np

from perception.sources import realsense as rsmod


def fake_pyrealsense2(color, depth_raw, calls, fail_starts=0):
    m = types.ModuleType("pyrealsense2")
    m.camera_info = types.SimpleNamespace(name=0, serial_number=1)
    m.stream = types.SimpleNamespace(color=0, depth=1)
    m.format = types.SimpleNamespace(bgr8=0, z16=1)

    class Dev:
        def __init__(self, serial):
            self.serial = serial

        def get_info(self, k):
            return self.serial if k == 1 else "Intel RealSense D415"

        def hardware_reset(self):
            calls.append(("reset", self.serial))

    class Ctx:
        def query_devices(self):
            return [Dev("AAA"), Dev("BBB")]

    class Config:
        def enable_device(self, s):
            calls.append(("enable_device", s))

        def enable_stream(self, *a):
            calls.append(("enable_stream", a))

    class Data:
        def __init__(self, arr):
            self.arr = arr

        def get_data(self):
            return self.arr

    class FrameSet:
        def get_color_frame(self):
            return Data(color)

        def get_depth_frame(self):
            return Data(depth_raw)

        def get_timestamp(self):
            return 2500.0  # ms

    class Profile:
        def get_device(self):
            sensor = types.SimpleNamespace(get_depth_scale=lambda: 0.001)
            return types.SimpleNamespace(first_depth_sensor=lambda: sensor)

    class Pipeline:
        def __init__(self, ctx):
            pass

        def start(self, cfg):
            calls.append(("start",))
            if sum(c == ("start",) for c in calls) <= fail_starts:
                raise RuntimeError("failed to set power state")
            return Profile()

        def try_wait_for_frames(self, timeout):
            calls.append(("wait", timeout))
            return True, FrameSet()

        def stop(self):
            calls.append(("stop",))

    class Align:
        def __init__(self, s):
            pass

        def process(self, f):
            return f

    m.context, m.config, m.pipeline, m.align = Ctx, Config, Pipeline, Align
    return m


class RealSenseSourceTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.color = np.full((4, 6, 3), 7, np.uint8)
        self.depth_raw = np.full((4, 6), 540, np.uint16)  # 540 mm
        fake = fake_pyrealsense2(self.color, self.depth_raw, self.calls)
        rsmod._CTX = None
        patches = [
            mock.patch.dict(sys.modules, {"pyrealsense2": fake}),
            mock.patch.object(rsmod, "_check_root"),
            mock.patch.object(rsmod.time, "sleep"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(setattr, rsmod, "_CTX", None)

    def test_frame_has_bgr_color_and_depth_in_metres(self):
        with rsmod.RealSenseSource(serial="BBB") as src:
            f = src.read()
        self.assertEqual(f.source_id, "BBB")
        self.assertEqual(f.index, 0)
        self.assertAlmostEqual(f.timestamp, 2.5)
        self.assertTrue(np.array_equal(f.color, self.color))
        self.assertIsNot(f.color, self.color)  # copied: the SDK recycles its buffers
        self.assertEqual(f.depth.dtype, np.float32)
        self.assertAlmostEqual(float(f.depth[0, 0]), 0.54, places=4)

    def test_resets_only_the_chosen_camera_and_waits_longer_for_first_frame(self):
        src = rsmod.RealSenseSource(serial="BBB")
        src.read()
        src.read()
        src.close()
        self.assertEqual([c for c in self.calls if c[0] == "reset"], [("reset", "BBB")])
        self.assertIn(("enable_device", "BBB"), self.calls)
        self.assertEqual([c[1] for c in self.calls if c[0] == "wait"], [15000, 2000])

    def test_no_reset_option_and_default_serial(self):
        src = rsmod.RealSenseSource(reset=False)
        self.assertEqual(src.serial, "AAA")
        self.assertFalse(any(c[0] == "reset" for c in self.calls))
        src.close()

    def test_close_is_idempotent(self):
        src = rsmod.RealSenseSource()
        src.close()
        src.close()
        self.assertEqual(sum(c == ("stop",) for c in self.calls), 1)
        self.assertIsNone(src.read())

    def _install_fake(self, fail_starts):
        fake = fake_pyrealsense2(self.color, self.depth_raw, self.calls, fail_starts=fail_starts)
        rsmod._CTX = None
        p = mock.patch.dict(sys.modules, {"pyrealsense2": fake})
        p.start()
        self.addCleanup(p.stop)

    def test_power_state_failure_is_recovered_by_another_reset_and_retry(self):
        self._install_fake(fail_starts=1)
        src = rsmod.RealSenseSource(serial="BBB")
        self.assertEqual(sum(c == ("start",) for c in self.calls), 2)
        self.assertEqual([c for c in self.calls if c[0] == "reset"], [("reset", "BBB")] * 2)  # initial + retry
        self.assertIsNotNone(src.read())
        src.close()

    def test_gives_up_with_a_clear_error_after_the_last_attempt(self):
        self._install_fake(fail_starts=99)
        with self.assertRaises(RuntimeError) as cm:
            rsmod.RealSenseSource(serial="BBB", max_start_attempts=3)
        self.assertIn("after 3 attempts", str(cm.exception))
        self.assertEqual(sum(c == ("start",) for c in self.calls), 3)

    def test_unknown_serial_raises(self):
        with self.assertRaises(RuntimeError):
            rsmod.RealSenseSource(serial="ZZZ")

    def test_root_check_message(self):
        with mock.patch.object(rsmod, "_check_root", side_effect=PermissionError("sudo")):
            with self.assertRaises(PermissionError):
                rsmod.RealSenseSource()


if __name__ == "__main__":
    unittest.main()
