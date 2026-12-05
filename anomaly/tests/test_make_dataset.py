"""Tests for scripts/make_dataset.py on a synthetic video (no real footage needed).

    cd anomaly && .venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_dataset as md  # noqa: E402

W, H, FPS = 640, 360, 30


def synth_video(path: Path, seconds=24, bgr=(40, 160, 40), blank_from=None, size=60) -> None:
    """White table, one coloured square drifting left to right; optionally nothing visible after blank_from s."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(seconds * FPS):
        t = i / FPS
        f = np.full((H, W, 3), 225, np.uint8)
        if blank_from is None or t < blank_from:
            x = int(100 + (W - 260) * (t / seconds))
            y = int(H / 2 + 40 * np.sin(t))
            cv2.rectangle(f, (x, y), (x + size, y + int(size * 0.8)), bgr, -1)
            cv2.rectangle(f, (x + 8, y + 8), (x + 30, y + 22), tuple(int(c * 0.7) for c in bgr), -1)  # texture
        vw.write(f)
    vw.release()


class MakeDataset(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def run_tool(self, video, *extra):
        out = self.tmp / "ds"
        # the synthetic cube never changes inside its own centred crop, so turn the duplicate filter off by default
        extra = list(extra) if "--min-diff" in extra else [*extra, "--min-diff", "0"]
        m = md.main(["--video", str(video), "--out", str(out), *extra])
        return out, m

    def test_green_video_makes_split_dataset(self):
        v = self.tmp / "g.mp4"
        synth_video(v)
        out, m = self.run_tool(v, "--colour", "green")
        good, held = list((out / "good").glob("*.png")), list((out / "test_good").glob("*.png"))
        self.assertGreater(len(good), 20)
        self.assertGreater(len(held), 3)
        self.assertLess(len(held), len(good))
        img = cv2.imread(str(good[0]))
        self.assertEqual(img.shape, (224, 224, 3))
        self.assertTrue((out / "manifest.json").exists() and (out / "preview.jpg").exists())
        self.assertEqual(m["totals"]["good"], len(good))
        # held-out blocks must not share a 4 s block with any training crop
        block = lambda p: int(float(p.stem.split("_")[-1][:-1]) / 4)  # noqa: E731
        self.assertFalse({block(p) for p in good} & {block(p) for p in held})

    def test_cube_is_centred_in_crop(self):
        v = self.tmp / "g.mp4"
        synth_video(v)
        out, _ = self.run_tool(v, "--colour", "green")
        img = cv2.imread(str(next((out / "good").glob("*.png"))))
        mask = md.Detector(*md.COLOURS["green"]).mask(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
        ys, xs = np.nonzero(mask)
        self.assertAlmostEqual(xs.mean(), 112, delta=14)
        self.assertAlmostEqual(ys.mean(), 112, delta=14)

    def test_auto_colour_finds_blue(self):
        v = self.tmp / "b.mp4"
        synth_video(v, bgr=(200, 80, 30))  # BGR blue
        _, m = self.run_tool(v, "--colour", "auto")
        self.assertAlmostEqual(m["videos"][0]["hue"], 108, delta=8)

    def test_red_wraps_around_hue_zero(self):
        v = self.tmp / "r.mp4"
        synth_video(v, bgr=(30, 30, 200))
        out, _ = self.run_tool(v, "--colour", "red")
        self.assertGreater(len(list((out / "good").glob("*.png"))), 20)

    def test_wrong_colour_fails_with_advice(self):
        v = self.tmp / "g.mp4"
        synth_video(v)
        with self.assertRaises(SystemExit) as cm:
            self.run_tool(v, "--colour", "blue")
        self.assertIn("no usable crops", str(cm.exception))

    def test_frames_without_cube_are_skipped(self):
        v = self.tmp / "g.mp4"
        synth_video(v, seconds=24, blank_from=12)
        out, m = self.run_tool(v, "--colour", "green")
        times = [float(p.stem.split("_")[-1][:-1]) for p in (out / "good").glob("*.png")]
        self.assertLess(max(times), 12.5)
        self.assertGreater(m["videos"][0]["no_cube"], 10)

    def test_duplicates_are_removed(self):
        v = self.tmp / "g.mp4"
        synth_video(v, seconds=12)
        _, with_dedup = self.run_tool(v, "--colour", "green", "--min-diff", "4")
        _, without = self.run_tool(v, "--colour", "green", "--min-diff", "0")
        self.assertLess(with_dedup["totals"]["good"] + with_dedup["totals"]["test_good"],
                        without["totals"]["good"] + without["totals"]["test_good"])

    def test_two_videos_share_one_dataset(self):
        a, b = self.tmp / "a.mp4", self.tmp / "b.mp4"
        synth_video(a)
        synth_video(b)
        out = self.tmp / "ds"
        m = md.main(["--video", str(a), str(b), "--out", str(out), "--colour", "green", "--min-diff", "0"])
        self.assertEqual(len(m["videos"]), 2)
        names = {p.name.split("_")[0] for p in (out / "good").glob("*.png")}
        self.assertEqual(names, {"a", "b"})

    def test_rerun_replaces_unless_append(self):
        v = self.tmp / "g.mp4"
        synth_video(v)
        out, m1 = self.run_tool(v, "--colour", "green")
        n1 = len(list((out / "good").glob("*.png")))
        self.run_tool(v, "--colour", "green")
        self.assertEqual(len(list((out / "good").glob("*.png"))), n1)

    def test_tracks_mode_uses_tracker_positions(self):
        v = self.tmp / "rec_raw.mp4"
        synth_video(v, seconds=12)
        # a tracker that runs at every 2nd frame and says the cube sits at a fixed (wrong) point
        lines = []
        for n in range(0, 12 * FPS, 2):
            lines.append(json.dumps({"video_t": n / FPS, "tracks": [
                {"key": "cube:1", "state": "visible", "seen": True, "c": [320, 180], "area": 4000}]}))
        (self.tmp / "rec_tracks.jsonl").write_text("\n".join(lines))
        out, m = self.run_tool(v, "--key", "cube:1", "--tracks", str(self.tmp / "rec_tracks.jsonl"),
                               "--block-s", "100", "--crop", "loose")
        self.assertGreater(m["totals"]["good"], 30)  # odd frames matched to the neighbouring update
        self.assertEqual(m["videos"][0]["no_cube"], 0)

    def test_roi_excludes_a_distractor(self):
        v = self.tmp / "two.mp4"
        vw = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for i in range(12 * FPS):
            f = np.full((H, W, 3), 225, np.uint8)
            cv2.rectangle(f, (40, 40), (140, 120), (40, 160, 40), -1)      # bigger green distractor, top-left
            cv2.rectangle(f, (420, 200), (470, 240), (40, 160, 40), -1)     # the cube, bottom-right
            vw.write(f)
        vw.release()
        out, _ = self.run_tool(v, "--colour", "green", "--roi", "0.5", "0.4", "1.0", "1.0", "--block-s", "100")
        img = cv2.imread(str(next((out / "good").glob("*.png"))))
        mask = md.Detector(*md.COLOURS["green"]).mask(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
        ys, xs = np.nonzero(mask)
        self.assertAlmostEqual(xs.mean(), 112, delta=14)  # centred on the cube, not the distractor

    def test_huge_blob_triggers_warning(self):
        v = self.tmp / "big.mp4"
        synth_video(v, seconds=8, size=300)
        _, m = self.run_tool(v, "--colour", "green", "--keep-edge")
        self.assertTrue(any("not a small cube" in w for w in m["videos"][0]["warnings"]))

    def test_tight_crop_hides_a_white_gripper_touching_the_brick(self):
        v = self.tmp / "grip.mp4"
        vw = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for i in range(12 * FPS):
            f = np.full((H, W, 3), 225, np.uint8)
            cv2.rectangle(f, (300, 160), (380, 230), (40, 160, 40), -1)            # the brick
            cv2.circle(f, (330, 190), 8, (250, 250, 250), -1)                       # glare spot inside it
            cv2.rectangle(f, (380, 150), (460, 240), (245, 245, 245), -1)           # white gripper at its edge
            cv2.rectangle(f, (100, 40), (200, 120), (40, 160, 40), -1)              # another green thing elsewhere
            vw.write(f)
        vw.release()
        out, m = self.run_tool(v, "--colour", "green", "--roi", "0.3", "0.3", "0.9", "1.0", "--block-s", "100")
        img = cv2.imread(str(next((out / "good").glob("*.png"))))
        self.assertEqual(img.shape, (224, 224, 3))
        bg = np.all(img == 127, axis=2)
        self.assertGreater(bg.mean(), 0.02)                      # background really painted out
        white = np.all(img > 235, axis=2)
        self.assertGreater(white.sum(), 50)                      # glare spot kept
        self.assertLess(white.sum(), 0.1 * 224 * 224)            # but not the gripper
        ys, xs = np.nonzero(~bg)
        self.assertGreater(xs.max() - xs.min(), 224 * 0.85)      # tight

    def test_tracks_mode_tight_crop_reads_hue_from_frame(self):
        v = self.tmp / "rec_raw.mp4"
        synth_video(v, seconds=12)
        lines = []
        for n in range(0, 12 * FPS, 2):  # the tracker follows the real cube (same motion as synth_video)
            t = n / FPS
            lines.append(json.dumps({"video_t": t, "tracks": [{"key": "cube:1", "state": "visible", "seen": True,
                "c": [100 + (W - 260) * (t / 12) + 30, H / 2 + 40 * np.sin(t) + 24], "area": 2880}]}))
        (self.tmp / "rec_tracks.jsonl").write_text("\n".join(lines))
        out, m = self.run_tool(v, "--key", "cube:1", "--tracks", str(self.tmp / "rec_tracks.jsonl"), "--block-s", "100")
        self.assertGreater(m["totals"]["good"], 30)

    def test_loose_mode_still_available(self):
        v = self.tmp / "g.mp4"
        synth_video(v)
        out, _ = self.run_tool(v, "--colour", "green", "--crop", "loose")
        img = cv2.imread(str(next((out / "good").glob("*.png"))))
        self.assertFalse(np.all(img == 127, axis=2).any())

    def test_crop_square_keeps_framing_at_border(self):
        f = np.zeros((100, 100, 3), np.uint8)
        c = md.crop_square(f, 2, 2, 400, pad=2.2, size=64)
        self.assertEqual(c.shape, (64, 64, 3))


if __name__ == "__main__":
    unittest.main()
