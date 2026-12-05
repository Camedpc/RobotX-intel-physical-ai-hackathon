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


def fake_pyrealsense2(color, depth_raw, calls, fail_starts=0):  # noqa: C901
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

    m.option = types.SimpleNamespace(enable_auto_exposure=10, exposure=11, gain=12, enable_auto_white_balance=13, white_balance=14)
    ranges = {11: (1.0, 165000.0, 1.0), 12: (0.0, 128.0, 1.0), 14: (2800.0, 6500.0, 10.0), 10: (0, 1, 1), 13: (0, 1, 1)}
    values = {10: 1.0, 11: 8500.0, 12: 24.0, 13: 1.0, 14: 4600.0}  # auto modes on; what they converged to
    m.color_values = values

    class ColorSensor:
        def supports(self, opt):
            return opt in values

        def get_option(self, opt):
            return values[opt]

        def get_option_range(self, opt):
            lo, hi, step = ranges[opt]
            return types.SimpleNamespace(min=lo, max=hi, step=step)

        def set_option(self, opt, v):
            calls.append(("set_option", opt, v))
            values[opt] = v

    class Profile:
        def get_device(self):
            sensor = types.SimpleNamespace(get_depth_scale=lambda: 0.001)
            return types.SimpleNamespace(first_depth_sensor=lambda: sensor, first_color_sensor=lambda: ColorSensor())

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


class FakeCameraCase(unittest.TestCase):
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


class RealSenseSourceTest(FakeCameraCase):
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


class ColourLockTest(FakeCameraCase):
    """Locking exposure / gain / white balance (fake driver: sequencing and clamping only)."""

    def src(self, **kw):
        s = rsmod.RealSenseSource(serial="BBB", **kw)
        self.addCleanup(s.close)
        self.values = sys.modules["pyrealsense2"].color_values
        return s

    def sets(self):
        return [c[1:] for c in self.calls if c[0] == "set_option"]

    def test_lock_freezes_what_the_auto_modes_had_converged_to(self):
        s = self.src()
        self.assertFalse(s.color_locked)
        out = s.lock_color()
        self.assertTrue(s.color_locked)
        self.assertEqual((out["auto_exposure"], out["auto_white_balance"]), (False, False))
        self.assertEqual((out["exposure_us"], out["gain"], out["white_balance_k"]), (8500.0, 24.0, 4600.0))  # unchanged values
        # the values were read BEFORE the autos went off: the autos are switched off first, then the values written
        self.assertEqual([x[0] for x in self.sets()[:2]], [10, 13])

    def test_manual_values_are_clamped_to_the_sensor_range_and_step(self):
        s = self.src()
        out = s.lock_color(exposure_us=999999, gain=-5, white_balance=4603)
        self.assertEqual((out["exposure_us"], out["gain"], out["white_balance_k"]), (165000.0, 0.0, 4600.0))

    def test_constructor_values_lock_at_start(self):
        s = self.src(exposure_us=6000, gain=16, white_balance=5000)
        self.assertTrue(s.color_locked)
        self.assertEqual((self.values[11], self.values[12], self.values[14]), (6000.0, 16.0, 5000.0))

    def test_lock_after_warm_up_frames_freezes_the_converged_values(self):
        s = self.src(lock_after_frames=3)
        for _ in range(3):
            s.read()
            self.assertFalse(s.color_locked)
        self.values[11] = 7000.0  # the auto mode settled somewhere else during the warm-up
        s.read()
        self.assertTrue(s.color_locked)
        self.assertEqual(self.values[11], 7000.0)  # frozen at the converged value, not the start-up one
        s.read()
        self.assertEqual(sum(1 for c in self.calls if c[0] == "set_option" and c[1] == 10), 1)  # only once

    def test_unlock_gives_it_back(self):
        s = self.src()
        s.lock_color()
        out = s.unlock_color()
        self.assertFalse(s.color_locked)
        self.assertEqual((out["auto_exposure"], out["auto_white_balance"]), (True, True))

    def test_device_without_a_colour_sensor(self):
        s = self.src()
        s._color_sensor = None
        self.assertFalse(s.can_lock_color)
        self.assertFalse(s.color_locked)
        self.assertIsNone(s.color_settings())
        with self.assertRaises(RuntimeError):
            s.lock_color()


if __name__ == "__main__":
    unittest.main()
