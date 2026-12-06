"""Repainting the kept objects in the standard colours (cubes green, bowls blue), shape kept."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from perception.app import LiveApp
from perception.tracking import STANDARD_COLOURS, ColorBlobDetector, ObjectClass, SceneTracker, render, render_masks

from synth import BLUE, ORANGE, RED, run, scene

CUBE, BOWL = STANDARD_COLOURS[ObjectClass.CUBE], STANDARD_COLOURS[ObjectClass.BASKET]


def near(pixel, colour, tol=12):
    return bool((np.abs(np.asarray(pixel, int) - np.asarray(colour)) <= tol).all())


class StandardColoursTest(unittest.TestCase):
    def setUp(self):
        # a red and a blue brick, an orange bowl with nothing in it
        self.img = scene(cubes=[((100, 100), RED), ((250, 100), BLUE)], baskets=[((400, 300), ORANGE)])
        self.tr = SceneTracker(ColorBlobDetector())
        run(self.tr, self.img, 5)
        self.keys = {t.key for t in self.tr.tracks}
        self.assertTrue({"cube:1", "cube:2", "basket:1"} <= self.keys, self.keys)

    def test_own_colours_by_default(self):
        out = render(self.img, self.tr.tracks, None, "grey", feather_px=0)
        self.assertTrue((out[100, 100] == self.img[100, 100]).all())

    def test_every_cube_green_and_bowl_blue(self):
        out = render(self.img, self.tr.tracks, None, "grey", feather_px=0, colours=STANDARD_COLOURS)
        self.assertTrue(near(out[100, 100], CUBE))  # was red
        self.assertTrue(near(out[100, 250], CUBE))  # was blue: looks the same as the red one now
        self.assertTrue(near(out[300, 400], BOWL))
        g = out[10, 10]
        self.assertTrue(g[0] == g[1] == g[2])  # the table is still grey

    def test_only_kept_objects_are_painted(self):
        out = render(self.img, self.tr.tracks, ["cube:1"], "grey", feather_px=0, colours=STANDARD_COLOURS)
        self.assertTrue(near(out[100, 100], CUBE))
        g = out[100, 250]
        self.assertTrue(g[0] == g[1] == g[2])
        out = render(self.img, self.tr.tracks, None, "grey", feather_px=0, hide=["cube:2"], colours=STANDARD_COLOURS)
        g = out[100, 250]
        self.assertTrue(g[0] == g[1] == g[2])

    def test_a_class_missing_from_the_map_keeps_its_own_colour(self):
        out = render(self.img, self.tr.tracks, None, "grey", feather_px=0, colours={ObjectClass.CUBE: CUBE})
        self.assertTrue(near(out[100, 100], CUBE))
        self.assertTrue((out[300, 400] == self.img[300, 400]).all())

    def test_shape_and_shading_are_kept(self):
        img = self.img.copy()
        cv2.rectangle(img, (100, 85), (115, 115), (0, 0, 150), -1)  # the right half of brick 1 in shadow
        cv2.circle(img, (92, 92), 3, (120, 120, 255), -1)  # a stud's highlight
        run(self.tr, img, 2)
        out = render(img, self.tr.tracks, ["cube:1"], "grey", feather_px=0, dilate_px=0, colours=STANDARD_COLOURS)
        lit, shadow, stud = (out[y, x].astype(int) for x, y in ((90, 105), (108, 100), (92, 92)))
        self.assertGreater(lit[1] - shadow[1], 25)  # the shadowed face stays darker
        self.assertGreater(stud.sum(), lit.sum() + 30)  # the highlight stays brighter
        for pixel in (lit, shadow, stud):
            self.assertGreater(pixel[1], max(pixel[0], pixel[2]))  # and all of it is green

    def test_a_cube_in_a_bowl_stays_a_cube(self):
        img = scene(cubes=[((400, 300), RED)], baskets=[((400, 300), ORANGE)])
        tr = SceneTracker(ColorBlobDetector())
        run(tr, img, 5)
        out = render(img, tr.tracks, None, "grey", feather_px=0, colours=STANDARD_COLOURS)
        self.assertTrue(near(out[300, 400], CUBE))
        self.assertTrue(near(out[300, 450], BOWL))

    def test_render_masks_matches_render(self):
        tracks = [t for t in self.tr.tracks if t.key in ("cube:1", "basket:1")]
        for colours in (None, STANDARD_COLOURS):
            a = render(self.img, self.tr.tracks, ["cube:1", "basket:1"], "grey", colours=colours)
            b = render_masks(self.img, [(t.cls, t.mask) for t in tracks], "grey", colours=colours)
            self.assertTrue(np.array_equal(a, b))


class LiveAppPaintTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        det = ColorBlobDetector()
        self.tr = SceneTracker(det)
        self.img = scene(cubes=[((100, 100), RED)], baskets=[((400, 300), ORANGE)])
        run(self.tr, self.img, 5)
        self.app = LiveApp(self.tr, det, None, roi_path=self.dir / "roi.json", out_dir=self.dir / "rec",
                           selection_path=self.dir / "selection.json")

    def test_p_toggles_the_paint_and_the_masked_view_follows(self):
        self.app.press("view")  # masked
        _, (_, _, masked) = self.app.compose(self.img, self.tr.tracks)
        self.assertTrue((masked[100, 100] == self.img[100, 100]).all())
        self.app.on_key(ord("p"))
        self.assertEqual(self.app.paint, "standard")
        _, (_, _, masked) = self.app.compose(self.img, self.tr.tracks)
        self.assertTrue(near(masked[100, 100], CUBE))
        self.assertTrue(near(masked[300, 400], BOWL))
        data = json.loads((self.dir / "selection.json").read_text())
        self.assertEqual(data["paint"], "standard")
        self.assertEqual(data["colours"], {"cube": list(CUBE), "basket": list(BOWL)})
        self.app.press("paint")
        self.assertEqual(self.app.paint, "own")
        self.assertNotIn("colours", json.loads((self.dir / "selection.json").read_text()))

    def test_paint_starts_from_the_argument(self):
        app = LiveApp(self.tr, self.app.detector, None, out_dir=self.dir / "rec", paint="standard")
        self.assertEqual(app._label("paint"), "Paint: standard [P]")
        with self.assertRaises(ValueError):
            LiveApp(self.tr, self.app.detector, None, out_dir=self.dir / "rec", paint="neon")


if __name__ == "__main__":
    unittest.main()
