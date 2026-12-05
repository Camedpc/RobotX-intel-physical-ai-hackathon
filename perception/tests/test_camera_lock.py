"""The Camera button: lock / unlock exposure and white balance on a camera that supports it."""

import json
import tempfile
import unittest
from pathlib import Path

from perception.app import LiveApp
from perception.tracking import ColorBlobDetector, SceneTracker

from synth import RED, scene


class FakeCamera:
    can_lock_color = True

    def __init__(self):
        self.locked = False
        self.calls = []

    @property
    def color_locked(self):
        return self.locked

    def color_settings(self):
        return {"auto_exposure": not self.locked, "auto_white_balance": not self.locked,
                "exposure_us": 8500.0, "gain": 24.0, "white_balance_k": 4600.0}

    def lock_color(self):
        self.locked = True
        self.calls.append("lock")
        return self.color_settings()

    def unlock_color(self):
        self.locked = False
        self.calls.append("unlock")
        return self.color_settings()


class CameraButtonTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        det = ColorBlobDetector()
        self.app = LiveApp(SceneTracker(det), det, None, roi_path=self.dir / "r.json", out_dir=self.dir / "rec")

    def test_without_an_adjustable_camera_the_button_is_inert_and_says_why(self):
        self.assertEqual(self.app.camera_state(), "fixed")
        self.assertEqual(self.app._label("camera"), "Camera: fixed")
        self.app.press("camera")
        self.assertIn("No adjustable camera", self.app._toast[0])

    def test_run_picks_up_a_source_that_can_lock_and_the_button_toggles_it(self):
        cam = FakeCamera()
        self.app.camera = cam  # what run() does with the frame source
        self.assertEqual((self.app.camera_state(), self.app._label("camera")), ("auto", "Camera: AUTO [L]"))
        self.app.on_key(ord("l"))
        self.assertEqual((self.app.camera_state(), self.app._label("camera")), ("locked", "Camera: LOCKED [L]"))
        self.assertIn("Camera LOCKED: exposure 8500 (sensor units), gain 24, white balance 4600 K", self.app._toast[0])
        self.app.press("camera")
        self.assertEqual(cam.calls, ["lock", "unlock"])
        self.assertIn("ON again", self.app._toast[0])

    def test_a_driver_error_does_not_crash_the_app(self):
        cam = FakeCamera()

        def boom():
            raise RuntimeError("option not supported")

        cam.lock_color = boom
        self.app.camera = cam
        self.app.press("camera")
        self.assertIn("option not supported", self.app._toast[0])

    def test_settings_are_stored_with_a_recording_and_the_change_is_logged(self):
        cam = FakeCamera()
        self.app.camera = cam
        img = scene(cubes=[((100, 100), RED)])
        self.app._latest = (img, None)
        self.app.press("record")
        self.app.press("camera")
        self.app.recorder.write(img, img, img)
        self.app.press("record")
        meta = json.loads(next((self.dir / "rec").glob("*_meta.json")).read_text())
        self.assertEqual(meta["camera"]["auto_exposure"], True)  # the state when recording started
        self.assertEqual(meta["changes"][0]["set"]["camera"]["auto_exposure"], False)  # and the change during it
        self.assertIn("CAMERA", next((self.dir / "rec").glob("*_events.log")).read_text())


if __name__ == "__main__":
    unittest.main()
