"""The tracker explains its decisions (events), the recorder writes them as a readable log, and
analyze() turns a recording's log into a short report with flags."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from perception.app import Recorder
from perception.app.analysis import analyze
from perception.tracking import ColorBlobDetector, ObjectClass, SceneTracker

from synth import RED, run, scene
from test_fixtures_and_carry import BLANK, CYAN_HUE, Scripted, mk


def kinds(tr):
    return [(e["kind"], e["key"]) for e in tr.events]


class TrackerEventsTest(unittest.TestCase):
    def test_new_state_reclaim_and_forgot_are_reported(self):
        tr = SceneTracker(ColorBlobDetector())
        base = scene(cubes=[((100, 100), RED)])
        seen = []
        for t in range(5):
            tr.update(base, t=float(t) * 0.1)
            seen += kinds(tr)
        self.assertEqual(seen, [("NEW", "cube:1")])
        empty = scene()
        states = []
        for i in range(8):
            tr.update(empty, t=0.5 + i * 0.1)
            states += [(e["kind"], e["info"]) for e in tr.events if e["kind"] == "STATE"]
        self.assertEqual(states, [("STATE", "visible -> moved_unseen")])
        reclaimed = []
        for i in range(5):
            tr.update(scene(cubes=[((400, 300), RED)]), t=1.5 + i * 0.1)
            reclaimed += [e for e in tr.events if e["kind"] == "RECLAIM"]
        self.assertEqual(len(reclaimed), 1)
        self.assertEqual(reclaimed[0]["key"], "cube:1")
        self.assertIn("moved_unseen -> visible", reclaimed[0]["info"])
        self.assertIn("same colour", reclaimed[0]["info"])
        self.assertIn("px", reclaimed[0]["info"])
        forgot = []
        for i in range(70):
            tr.update(empty, t=3.0 + i * 0.1)
            forgot += [e for e in tr.events if e["kind"] == "FORGOT"]
        self.assertEqual([e["key"] for e in forgot], ["cube:1"])

    def test_events_are_reset_every_update(self):
        tr = SceneTracker(ColorBlobDetector())
        run(tr, scene(cubes=[((100, 100), RED)]), 5)
        tr.update(scene(cubes=[((100, 100), RED)]))
        self.assertEqual(tr.events, [])

    def test_bowl_pieces_merged_back_are_reported_as_absorb(self):
        det = Scripted()
        tr = SceneTracker(det)
        det.dets = [mk(ObjectClass.BASKET, 100, 150, 540, 250, CYAN_HUE)]
        for i in range(5):
            tr.update(BLANK, t=i * 0.1)
        det.dets = [mk(ObjectClass.BASKET, 100, 150, 300, 250, CYAN_HUE), mk(ObjectClass.CUBE, 470, 160, 540, 240, 98.0)]
        tr.update(BLANK, t=1.0)
        absorb = [e for e in tr.events if e["kind"] == "ABSORB"]
        self.assertEqual([e["key"] for e in absorb], ["basket:1"])
        self.assertIn("2 piece(s)", absorb[0]["info"])
        for i in range(3):  # still in pieces: no repeated log line
            tr.update(BLANK, t=1.1 + i * 0.1)
            self.assertEqual([e for e in tr.events if e["kind"].startswith("ABSORB")], [])
        det.dets = [mk(ObjectClass.BASKET, 100, 150, 540, 250, CYAN_HUE)]
        tr.update(BLANK, t=2.0)
        done = [e for e in tr.events if e["kind"] == "ABSORBED"]
        self.assertEqual([e["key"] for e in done], ["basket:1"])
        self.assertIn("4 update(s)", done[0]["info"])

    def test_a_big_blob_of_another_colour_next_to_a_brick_is_a_new_brick_not_a_hand(self):
        det = Scripted()
        tr = SceneTracker(det)
        brick = mk(ObjectClass.CUBE, 300, 300, 340, 340, 178.0)
        det.dets = [brick]
        for i in range(5):
            tr.update(BLANK, t=i * 0.1)
        near_camera = mk(ObjectClass.CUBE, 345, 300, 445, 400, 140.0)  # 6x the area, but purple, not red
        det.dets = [brick, near_camera]
        for i in range(5):
            tr.update(BLANK, t=1.0 + i * 0.1)
        self.assertEqual([t.key for t in tr.tracks], ["cube:1", "cube:2"])

    def test_ignored_detections_say_why(self):
        det = Scripted()
        tr = SceneTracker(det)
        brick = mk(ObjectClass.CUBE, 300, 300, 340, 340, 178.0)
        det.dets = [brick]
        for i in range(5):
            tr.update(BLANK, t=i * 0.1)
        det.dets = [brick, mk(ObjectClass.CUBE, 345, 300, 445, 400, 178.0)]  # a hand-sized blob right next to it
        tr.update(BLANK, t=1.0)
        ign = [e for e in tr.events if e["kind"] == "IGNORED"]
        self.assertEqual(len(ign), 1)
        self.assertIn("oversized blob next to a brick", ign[0]["info"])
        self.assertEqual([t.key for t in tr.tracks], ["cube:1"])  # and no phantom brick was issued


class EventsLogTest(unittest.TestCase):
    def test_recorder_writes_a_readable_events_log(self):
        with tempfile.TemporaryDirectory() as d:
            tr = SceneTracker(ColorBlobDetector())
            img = scene(cubes=[((100, 100), RED)])
            rec = Recorder(d, fps=10)
            rec.start(now=0.0)
            for k in range(5):
                tr.update(img, t=k * 0.1)
                rec.log_update(k * 0.1, None, tr.tracks, [], captured_at=k / 10 + 0.01, events=tr.events, ms=40.0 + k)
            rec.log_event("SELECT", "cube:1", "cube:1: normal -> focus", now=0.45)
            rec.write(img, img, img, now=0.0)
            rec.stop()
            text = next(Path(d).glob("*_events.log")).read_text().splitlines()
            self.assertTrue(text[0].startswith("#"))
            self.assertRegex(text[1], r"^\s+0\.\d\ds  NEW      cube:1\s+at \(\d+,\d+\) area \d+")
            self.assertRegex(text[2], r"SELECT   cube:1")
            rows = [json.loads(line) for line in next(Path(d).glob("*_tracks.jsonl")).read_text().splitlines()]
            self.assertEqual([r["ms"] for r in rows], [40.0, 41.0, 42.0, 43.0, 44.0])
            self.assertEqual(sum(len(r["events"]) for r in rows), 1)


def write_recording(d: Path, rows: list[dict], meta=None) -> Path:
    stem = d / "rec_test"
    (d / "rec_test_tracks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "rec_test_meta.json").write_text(json.dumps({"fps": 10, **(meta or {})}))
    return stem


def trk(key, state="visible", seen=True, c=(100, 100), area=2000):
    return {"key": key, "state": state, "seen": seen, "c": list(c), "area": area, "hue": 100.0, "in": None, "amb": []}


class AnalysisTest(unittest.TestCase):
    def rows(self):
        out = []
        for i in range(120):  # 12 s at 10 Hz
            t = i / 10
            tracks = [trk("basket:1", c=(400, 300), area=30000), trk("cube:1"), trk("cube:2", c=(200, 100))]
            events = []
            if i == 35:  # a cube is born late, oversized, and short-lived; cube:2 teleports
                events.append({"kind": "NEW", "key": "cube:3", "info": "at (500,300) area 9000 hue 98"})
            if 35 <= i < 45:
                tracks.append(trk("cube:3", c=(500, 300), area=9000))
            if i >= 60:
                tracks[2] = trk("cube:2", c=(200 + 400, 100))  # +400 px jump at i == 60
            if 70 <= i < 105:
                tracks[0] = trk("basket:1", state="moved_unseen", seen=False, c=(400, 300), area=30000)  # bowl out of sight 3 s
            out.append({"n": i, "t": 50 + t, "video_t": t, "depth": None, "ms": 80.0 + (i % 5), "tracks": tracks,
                        "forgotten": ["cube:3"] if i == 45 else [], "events": events,
                        "selection": {"mode": "focus", "focus": ["cube:1"], "hidden": []} if i >= 80 else {"mode": "all_but_hidden", "focus": [], "hidden": []}})
        return out

    def test_report_has_the_sections_and_flags_the_problems(self):
        with tempfile.TemporaryDirectory() as d:
            report = analyze(write_recording(Path(d), self.rows()))
        for needle in ("120 tracker updates over 11.9 s", "tracker time: mean", "-- ids issued", "-- tracks", "-- decision events",
                       "-- selection over time", "-- FLAGS"):
            self.assertIn(needle, report)
        self.assertRegex(report, r"LATE-ID  cube:3 was born at 3\.5s")
        self.assertRegex(report, r"OVERSIZE cube:3 .*x a typical brick")
        self.assertRegex(report, r"SHORT    cube:3 lived only")
        self.assertRegex(report, r"JUMP     cube:2 moved 400px in one update at 6\.0s")
        self.assertRegex(report, r"BOWL-OUT basket:1 not detected for 3\.\ds from 7\.0s")
        self.assertIn("cube: 3 ids issued, at most 3 alive", report)
        self.assertIn("FORGOT at 4.5s", report)
        self.assertIn("focus=['cube:1']", report)

    def test_latency_is_reported_and_a_slow_tracker_is_flagged(self):
        rows = [{"n": i, "t": i / 10, "video_t": i / 10, "depth": None, "ms": 90.0, "lat_ms": 130.0 + i, "tracks": [trk("cube:1")],
                 "forgotten": [], "events": [], "selection": None} for i in range(30)]
        with tempfile.TemporaryDirectory() as d:
            report = analyze(write_recording(Path(d), rows, {"follow_ms": 1.2}))
        self.assertIn("overlay latency of the tracker", report)
        self.assertIn("per-frame follower: 1.2 ms", report)
        self.assertRegex(report, r"LATENCY  the tracker's result is on average 14\d ms old")
        fast = [dict(r, lat_ms=40.0) for r in rows]
        with tempfile.TemporaryDirectory() as d:
            self.assertNotIn("LATENCY", analyze(write_recording(Path(d), fast)))

    def test_a_clean_recording_has_no_flags(self):
        rows = [{"n": i, "t": i / 10, "video_t": i / 10, "depth": None, "ms": 50.0, "tracks": [trk("cube:1")],
                 "forgotten": [], "events": [], "selection": None} for i in range(30)]
        with tempfile.TemporaryDirectory() as d:
            report = analyze(write_recording(Path(d), rows))
        self.assertIn("-- FLAGS: none", report)

    def test_dropped_depth_and_stalls_are_flagged(self):
        rows = [{"n": i, "t": i, "video_t": float(i) if i < 3 else i + 2.0, "depth": None, "tracks": [trk("cube:1")],
                 "forgotten": [], "events": [], "selection": None} for i in range(6)]
        with tempfile.TemporaryDirectory() as d:
            report = analyze(write_recording(Path(d), rows, {"depth_dropped": 4}))
        self.assertIn("TIMING   an update gap of 3.00 s", report)
        self.assertIn("DEPTH    4 depth frame(s) dropped", report)

    def test_empty_log(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(analyze(write_recording(Path(d), [])), "no tracker updates in this recording")


if __name__ == "__main__":
    unittest.main()
