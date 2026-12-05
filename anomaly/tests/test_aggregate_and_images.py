"""Tests for scripts/aggregate.py and scripts/make_crops_from_images.py (synthetic data)."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import aggregate as ag  # noqa: E402
import make_crops_from_images as mci  # noqa: E402


class Aggregate(unittest.TestCase):
    def write_csv(self, tmp, good, bad):
        p = tmp / "scores.csv"
        with p.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["folder", "name", "score", "zone"])
            for folder, clip, scores in (("good", "g1", good), ("bad", "b1", bad)):
                for i, s in enumerate(scores):
                    w.writerow([folder, f"{clip}_{i * 0.2:07.2f}s", s, s])
        return p

    def test_auroc(self):
        self.assertEqual(ag.auroc([0.1, 0.2], [0.8, 0.9]), 1.0)
        self.assertEqual(ag.auroc([0.8, 0.9], [0.1, 0.2]), 0.0)
        self.assertEqual(ag.auroc([0.5], [0.5]), 0.5)

    def test_windows_need_enough_frames(self):
        frames = [(i * 0.2, 0.5) for i in range(20)]  # 5 fps for 4 s
        w = ag.windows(frames, 1.0, 3)
        self.assertTrue(w and all(len(sc) >= 3 for _, sc in w))
        self.assertEqual(ag.windows(frames, 1.0, 99), [])

    def test_window_mean_beats_single_frame_when_one_frame_is_noisy(self):
        rng = np.random.default_rng(0)
        good = list(0.3 + 0.05 * rng.standard_normal(60))
        bad = list(0.55 + 0.05 * rng.standard_normal(60))
        good[10] = 0.9  # one odd good frame
        tmp = Path(tempfile.mkdtemp())
        out = []
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ag.main(["--csv", str(self.write_csv(tmp, good, bad)), "--good", "good", "--bad", "bad", "--window", "2"])
        text = buf.getvalue()
        line = {l.split()[0]: l.split() for l in text.splitlines() if l.split() and l.split()[0] in ag.STATS}
        self.assertGreater(float(line["mean"][1]), float(line["single"][1]))
        self.assertIn("DEFECT", text)
        self.assertIn("GOOD", text)


class CropsFromImages(unittest.TestCase):
    def test_makes_tight_crops_and_drops_frames_without_a_brick(self):
        tmp = Path(tempfile.mkdtemp())
        src, out = tmp / "src", tmp / "out"
        src.mkdir()
        for i in range(6):
            f = np.full((360, 640, 3), 225, np.uint8)
            if i < 5:
                cv2.rectangle(f, (250, 150), (350, 230), (40, 160, 40), -1)
                cv2.rectangle(f, (350, 140), (420, 240), (245, 245, 245), -1)  # white gripper at the brick edge
            cv2.imwrite(str(src / f"ep001_f{i:04d}.png"), f)
        st = mci.main(["--images", str(src), "--prefix", "ep001", "--colour", "green", "--out", str(out)])
        self.assertEqual(st["kept"], 5)
        self.assertEqual(st["no_cube"], 1)
        crop = cv2.imread(str(next(out.glob("*.png"))))
        self.assertEqual(crop.shape, (224, 224, 3))
        self.assertGreater(np.all(crop == 127, axis=2).mean(), 0.02)  # grey background
        self.assertEqual(int(np.all(crop > 235, axis=2).sum()), 0)    # no gripper pixels

    def test_prefix_filters_files(self):
        tmp = Path(tempfile.mkdtemp())
        src = tmp / "src"
        src.mkdir()
        f = np.full((360, 640, 3), 225, np.uint8)
        cv2.rectangle(f, (250, 150), (350, 230), (40, 160, 40), -1)
        for name in ("ep001_f0.png", "ep002_f0.png"):
            cv2.imwrite(str(src / name), f)
        st = mci.main(["--images", str(src), "--prefix", "ep002", "--colour", "green", "--out", str(tmp / "o")])
        self.assertEqual(st["frames"], 1)


if __name__ == "__main__":
    unittest.main()
