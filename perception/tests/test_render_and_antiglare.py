import unittest
from pathlib import Path

import cv2
import numpy as np

from perception.antiglare import fuse, glare_score, warp_to_reference
from perception.sources import ImageSource
from perception.tracking import ColorBlobDetector, SceneTracker, render

from synth import GREEN, RED, run, scene


class RenderTest(unittest.TestCase):
    def setUp(self):
        self.img = scene(cubes=[((100, 100), RED), ((250, 100), GREEN)])
        self.tr = SceneTracker(ColorBlobDetector())
        run(self.tr, self.img, 5)

    def test_keep_one_greys_the_rest(self):
        out = render(self.img, self.tr.tracks, ["cube:1"], "grey", feather_px=0)
        self.assertTrue((out[100, 100] == self.img[100, 100]).all())  # kept: colour
        g = out[100, 250]
        self.assertTrue(g[0] == g[1] == g[2])  # other cube: grey

    def test_black_mode(self):
        out = render(self.img, self.tr.tracks, ["cube:2"], "black", feather_px=0)
        self.assertTrue((out[100, 100] == 0).all())
        self.assertTrue((out[100, 250] == self.img[100, 250]).all())

    def test_hidden_kept_id_shows_nothing(self):
        run(self.tr, scene(cubes=[((250, 100), GREEN)], occluders=[(60, 60, 140, 140)]), 10)
        out = render(self.img, self.tr.tracks, ["cube:1"], "black", feather_px=0)
        self.assertEqual(int(out.max()), 0)

    def test_none_keeps_everything(self):
        out = render(self.img, self.tr.tracks, None, "grey", feather_px=0)
        self.assertTrue((out[100, 100] == self.img[100, 100]).all())
        self.assertTrue((out[100, 250] == self.img[100, 250]).all())


class AntiglareTest(unittest.TestCase):
    def test_fuse_removes_non_overlapping_highlights(self):
        base = np.full((200, 300, 3), 150, np.uint8)
        a, b = base.copy(), base.copy()
        a[40:80, 40:80] = 255  # glare only in A
        b[120:160, 200:240] = 255  # glare only in B
        out = fuse(a, b)
        self.assertLess(int(out[60, 60].max()), 200)
        self.assertLess(int(out[140, 220].max()), 200)
        self.assertGreater(glare_score(a)[60, 60], 0.9)

    def test_warp_identity(self):
        img = np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8)
        out = warp_to_reference(img, np.eye(3), img.shape)
        self.assertTrue(np.array_equal(out, img))


class SourcesTest(unittest.TestCase):
    def test_image_source_repeats(self):
        p = Path(__file__).parent / "fixtures" / "scene.webp"
        frames = list(ImageSource(p, repeat=4))
        self.assertEqual([f.index for f in frames], [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
