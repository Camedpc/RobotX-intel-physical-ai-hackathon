"""The overhead safety check: bricks off the plates, bricks out of the arm's reach."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from perception.safety import SafetyConfig, SafetyMonitor, draw

# BGR
RED = (30, 30, 230)
ORANGE = (0, 128, 255)
LAVENDER = (220, 160, 180)
TABLE = (250, 250, 250)
WHOLE = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
LEFT_HALF = ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0))
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "safety_check.py"


def scene(bricks, bowl=ORANGE):
    """A white table, a bowl on the left and 30 px red bricks centred at ``bricks``."""
    frame = np.full((480, 640, 3), TABLE, np.uint8)
    cv2.circle(frame, (150, 300), 80, bowl, -1)
    for x, y in bricks:
        cv2.rectangle(frame, (x - 15, y - 15), (x + 15, y + 15), RED, -1)
    return frame


def run(monitor, frames, fps=10):
    return [monitor.step(frame, index / fps) for index, frame in enumerate(frames)]


def monitor(**kwargs):
    kwargs.setdefault("workspace", WHOLE)
    kwargs.setdefault("table", WHOLE)
    return SafetyMonitor(SafetyConfig(**kwargs))  # the hackathon colours: red bricks, an orange bowl


class SafetyTest(unittest.TestCase):
    def test_bricks_on_the_plate_are_fine(self):
        last = run(monitor(), [scene([(105, 300), (195, 300), (150, 300), (300, 100)])] * 25)[-1]
        self.assertEqual(len(last.bricks), 4)
        self.assertEqual([b.key for b in last.loose], [b.key for b in last.bricks if b.centroid[0] > 250])
        self.assertTrue(last.ok)

    def test_more_than_two_bricks_off_the_plates_alarm_after_the_hold(self):
        frames = [scene([(150, 300), (300, 100), (400, 100), (500, 100)])] * 30
        statuses = run(monitor(hold_s=1.0), frames)
        self.assertEqual(len(statuses[-1].loose), 3)
        seen = next(s.t for s in statuses if len(s.loose) == 3)
        first = next(s.t for s in statuses if "loose" in s.alarms)
        self.assertAlmostEqual(first - seen, 1.0)
        self.assertIn("3 bricks outside the plates", statuses[-1].alarms["loose"])
        self.assertTrue(run(monitor(max_loose=3), frames)[-1].ok)

    def test_a_brick_lying_out_of_reach_alarms_a_moving_one_does_not(self):
        still = run(monitor(workspace=LEFT_HALF), [scene([(150, 300), (500, 100)])] * 25)
        self.assertIn("out_of_reach", still[-1].alarms)

        moving = [scene([(150, 300), (400 + 8 * step, 100)]) for step in range(25)]  # carried across, 2.4 s
        statuses = run(monitor(workspace=LEFT_HALF), moving)
        self.assertTrue(statuses[-1].out_of_reach)
        self.assertFalse(any("out_of_reach" in s.alarms for s in statuses))

    def test_a_pale_bowl_the_tracker_misses_still_counts_as_a_plate(self):
        last = run(monitor(), [scene([(105, 300), (195, 300), (150, 300)], bowl=LAVENDER)] * 25)[-1]
        self.assertEqual(len(last.bricks), 3)
        self.assertFalse(last.loose)
        self.assertTrue(last.ok)

    def test_detections_off_the_table_are_ignored(self):
        table = ((0.0, 0.4), (1.0, 0.4), (1.0, 1.0), (0.0, 1.0))
        last = run(monitor(table=table, workspace=table), [scene([(150, 300), (300, 60), (400, 60), (500, 60)])] * 25)[-1]
        self.assertEqual(len(last.bricks), 1)
        self.assertTrue(last.ok)

    def test_draw_keeps_the_frame_size(self):
        m = monitor()
        frame = scene([(150, 300), (300, 100), (400, 100), (500, 100)])
        self.assertEqual(draw(frame, run(m, [frame] * 3)[-1], m).shape, frame.shape)

    def test_script_on_a_video(self):
        spec = importlib.util.spec_from_file_location("safety_check", SCRIPT)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        frame = scene([(150, 300), (300, 100), (400, 100), (500, 100)])
        with tempfile.TemporaryDirectory() as folder:
            video, whole = Path(folder) / "clip.avi", Path(folder) / "whole.json"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 10, (640, 480))
            for _ in range(30):
                writer.write(frame)
            writer.release()
            whole.write_text(json.dumps({"roi": WHOLE}))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = script.main(
                    [str(video), "--table", str(whole), "--workspace", str(whole), "--colours", "none",
                     "--fps", "10", "--json"]
                )
        lines = [json.loads(line) for line in out.getvalue().splitlines() if line.startswith("{")]
        self.assertEqual(code, 2)
        self.assertEqual([(line["alarm"], line["on"]) for line in lines], [("loose", True)])


if __name__ == "__main__":
    unittest.main()
