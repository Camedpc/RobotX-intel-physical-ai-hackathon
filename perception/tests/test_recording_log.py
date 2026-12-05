"""The recorder keeps what is needed to replay a live run: depth frames, a track log, settings, calibration."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from perception.app import LiveApp, Recorder, Worker
from perception.app import recorder as recorder_module
from perception.app.recorder import decode_depth, encode_depth
from perception.app.replay import recording_stem, replay
from perception.tracking import ColorBlobDetector, SceneTracker

from synth import BLUE, GREEN, H, RED, W, scene


def one_track_tracker():
    tr = SceneTracker(ColorBlobDetector())
    img = scene(cubes=[((100, 100), RED)])
    for _ in range(5):
        tr.update(img)
    return tr, img


class DepthEncodingTest(unittest.TestCase):
    def test_round_trip_to_the_millimetre_and_no_data_is_zero(self):
        d = np.array([[0.5, 1.2346], [np.nan, -1.0]], np.float32)
        out = decode_depth(encode_depth(d))
        self.assertAlmostEqual(float(out[0, 0]), 0.5, places=3)
        self.assertAlmostEqual(float(out[0, 1]), 1.235, places=3)
        self.assertEqual(float(out[1, 0]), 0.0)
        self.assertEqual(float(out[1, 1]), 0.0)


class RecorderLogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_log_depth_meta_and_calibration_are_written(self):
        tr, img = one_track_tracker()
        depth = np.full((H, W), 1.5, np.float32)
        rec = Recorder(self.dir, fps=10)
        rec.start(now=0.0, meta={"roi": None, "note": "x"}, calibration=(img, depth))
        for k in range(3):
            rec.write(img, img, img, now=k / 10)
            rec.log_update(10.0 + k / 10, depth, tr.tracks, forgotten=["cube:9"] if k == 2 else [], captured_at=k / 10)
        saved = rec.stop()
        self.assertEqual(len(saved), 3)

        stem = recording_stem(saved[0])
        rows = [json.loads(line) for line in Path(f"{stem}_tracks.jsonl").read_text().splitlines()]
        self.assertEqual([r["n"] for r in rows], [0, 1, 2])
        self.assertEqual([r["video_t"] for r in rows], [0.0, 0.1, 0.2])
        self.assertEqual(rows[2]["forgotten"], ["cube:9"])
        self.assertEqual(rows[0]["tracks"][0]["key"], "cube:1")
        self.assertEqual(rows[0]["tracks"][0]["state"], "visible")
        png = cv2.imread(str(Path(f"{stem}_depth") / rows[1]["depth"]), cv2.IMREAD_UNCHANGED)
        self.assertEqual(png.dtype, np.uint16)
        self.assertAlmostEqual(float(decode_depth(png)[5, 5]), 1.5, places=3)

        meta = json.loads(Path(f"{stem}_meta.json").read_text())
        self.assertEqual((meta["fps"], meta["size"], meta["updates"], meta["depth_saved"], meta["depth_dropped"]),
                         (10.0, [W, H], 3, 3, 0))
        self.assertEqual(meta["note"], "x")
        self.assertTrue((self.dir / meta["calibration"]["color"]).exists())
        self.assertTrue((self.dir / meta["calibration"]["depth"]).exists())
        self.assertTrue({"tracks.jsonl", "meta.json", "depth"} <= {p.name.split("_", 3)[-1] for p in rec.extra_paths})

    def test_colour_only_recording_has_no_depth_files(self):
        tr, img = one_track_tracker()
        rec = Recorder(self.dir, fps=10)
        rec.start(now=0.0)
        rec.write(img, img, img, now=0.0)
        rec.log_update(0.0, None, tr.tracks, captured_at=0.0)
        rec.stop()
        row = json.loads(next(self.dir.glob("*_tracks.jsonl")).read_text().splitlines()[0])
        self.assertIsNone(row["depth"])

    def test_log_is_ignored_when_not_recording(self):
        tr, _ = one_track_tracker()
        rec = Recorder(self.dir)
        rec.log_update(0.0, None, tr.tracks)  # must not raise or create files
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_a_slow_disk_drops_depth_frames_but_never_log_lines(self):
        tr, img = one_track_tracker()
        depth = np.full((H, W), 1.0, np.float32)
        release, started = threading.Event(), threading.Event()
        real = cv2.imwrite

        def slow_imwrite(*a, **k):
            started.set()
            release.wait(5)
            return real(*a, **k)

        rec = Recorder(self.dir, fps=10, max_pending_depth=2)
        rec.start(now=0.0)
        with mock.patch.object(recorder_module.cv2, "imwrite", slow_imwrite):
            rec.log_update(0.0, depth, tr.tracks, captured_at=0.0)
            self.assertTrue(started.wait(5))  # the writer is now stuck on the first frame
            for k in range(1, 7):
                rec.log_update(k / 10, depth, tr.tracks, captured_at=k / 10)
            release.set()
            rec.write(img, img, img, now=0.0)
            rec.stop()
        stem = recording_stem(next(self.dir.glob("*_meta.json")))
        rows = [json.loads(line) for line in Path(f"{stem}_tracks.jsonl").read_text().splitlines()]
        meta = json.loads(Path(f"{stem}_meta.json").read_text())
        self.assertEqual(len(rows), 7)
        self.assertGreater(meta["depth_dropped"], 0)
        self.assertEqual(sum(r["depth"] is None for r in rows), meta["depth_dropped"])
        self.assertEqual(meta["depth_saved"], 7 - meta["depth_dropped"])


class WorkerLoggingTest(unittest.TestCase):
    def test_the_tracker_thread_logs_every_update_while_recording(self):
        with tempfile.TemporaryDirectory() as d:
            det = ColorBlobDetector()
            worker = Worker(SceneTracker(det))
            worker.start()
            app = LiveApp(worker.tracker, det, worker, out_dir=Path(d), fps=10)
            self.assertEqual(worker.on_update, app.log_update)  # the app hooks itself up
            img, depth = scene(cubes=[((100, 100), RED)]), np.full((H, W), 1.0, np.float32)
            app.press("record")
            try:
                for i in range(3):
                    seen = worker.updates
                    worker.submit(img, depth, 50.0 + i)
                    deadline = time.time() + 5
                    while worker.updates == seen and time.time() < deadline:
                        time.sleep(0.01)
                app.recorder.write(img, img, img)
            finally:
                worker.stop()
                app.press("record")
            rows = [json.loads(line) for line in next(Path(d).glob("*_tracks.jsonl")).read_text().splitlines()]
            self.assertEqual([r["t"] for r in rows], [50.0, 51.0, 52.0])
            self.assertTrue(all(r["depth"] for r in rows))
            self.assertTrue(all(r["lat_ms"] is not None and r["lat_ms"] >= r["ms"] for r in rows))  # published after it ran
            self.assertTrue(all(b - a > 0 for a, b in zip([r["video_t"] for r in rows], [r["video_t"] for r in rows][1:])))


class RecordReplayRoundTripTest(unittest.TestCase):
    """Drive the live app's logging path, then replay the files: the tracker must see the same thing."""

    FPS = 10

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.det = ColorBlobDetector()
        self.tr = SceneTracker(self.det)
        self.app = LiveApp(self.tr, self.det, None, roi_path=self.dir / "roi.json", out_dir=self.dir / "rec", fps=self.FPS)

    def frames(self):
        base = dict(cubes=[((100, 100), RED), ((300, 100), GREEN), ((300, 300), BLUE)])
        hidden = dict(cubes=[((300, 100), GREEN), ((300, 300), BLUE)], occluders=[(60, 60, 140, 140)])
        return [scene(**base)] * 10 + [scene(**hidden)] * 12 + [scene(**base)] * 10

    def test_replay_reproduces_the_live_states_and_reports_events(self):
        depth = np.full((H, W), 1.2, np.float32)
        frames = self.frames()
        self.app._latest = (frames[0], depth)
        self.app.press("calibrate")
        self.assertIsNotNone(self.app._calib)
        self.app.press("record")
        t0 = self.app.recorder._t0
        for k, img in enumerate(frames):
            now, ts = t0 + (k + 0.5) / self.FPS, 100.0 + k / self.FPS
            tracks = list(self.tr.update(img, depth, t=ts))
            self.app.log_update(ts, depth, tracks, self.tr.forgotten, captured_at=now)
            _, parts = self.app.compose(img, tracks)
            self.app.recorder.write(*parts, now=now)
        self.app.press("record")

        stem = recording_stem(next((self.dir / "rec").glob("*_raw.mp4")))
        res = replay(stem)
        self.assertEqual(res.updates, len(frames))
        self.assertEqual(res.differences, [])
        text = "\n".join(res.events)
        self.assertIn("NEW      cube:1", text)
        # flat depth says nothing covers the spot, so the vanished red cube counts as "moved away" ...
        self.assertIn("cube:1    visible -> moved_unseen", text)
        self.assertIn("cube:1    moved_unseen -> visible", text)  # ... and comes back under the same id
        self.assertNotIn("cube:4", text)

    def test_replay_notices_when_the_tracker_behaves_differently(self):
        frames = self.frames()
        self.app._latest = (frames[0], None)
        self.app.press("calibrate")
        self.app.press("record")
        t0 = self.app.recorder._t0
        for k, img in enumerate(frames):
            now, ts = t0 + (k + 0.5) / self.FPS, 100.0 + k / self.FPS
            tracks = list(self.tr.update(img, None, t=ts))
            self.app.log_update(ts, None, tracks, self.tr.forgotten, captured_at=now)
            self.app.recorder.write(img, img, img, now=now)
        self.app.press("record")
        path = next((self.dir / "rec").glob("*_tracks.jsonl"))
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[15]["tracks"][0]["state"] = "moved_unseen"  # pretend the live run said something else here
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        res = replay(path)
        self.assertEqual(len(res.differences), 1)
        self.assertIn("moved_unseen", res.differences[0])


if __name__ == "__main__":
    unittest.main()
