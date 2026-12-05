"""Shadows darken a brick without changing its hue; lamp glare punches white holes in it. Neither may break detection."""

import unittest

import cv2
import numpy as np

from perception.tracking import ColorBlobConfig, ColorBlobDetector

H, W = 480, 640


def bgr(h, s, v):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def table():
    return np.full((H, W, 3), bgr(0, 8, 200), np.uint8)  # a pale table


def cubes(cfg, img):
    return [d for d in ColorBlobDetector(cfg).detect(img).detections if d.cls.value == "cube"]


GREEN_ONLY = ((79.0, 14.0),)
RED_ONLY = ((178.0, 5.0),)


class ShadowTest(unittest.TestCase):
    def test_a_brick_in_shadow_is_still_a_brick_when_its_colour_is_listed(self):
        img = table()
        img[200:240, 300:350] = bgr(79, 200, 50)  # dark green: below the generic brightness gate (70)
        self.assertEqual(len(cubes(ColorBlobConfig(cube_hues=GREEN_ONLY, dark_known=False), img)), 0)
        found = cubes(ColorBlobConfig(cube_hues=GREEN_ONLY), img)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].centroid[0], 325, delta=2)

    def test_the_shaded_face_of_a_brick_is_part_of_its_outline(self):
        img = table()
        img[200:230, 300:350] = bgr(79, 200, 110)  # lit top
        img[230:245, 300:350] = bgr(76, 190, 42)  # shaded front face
        d = cubes(ColorBlobConfig(cube_hues=GREEN_ONLY), img)[0]
        ys, xs = np.nonzero(d.mask)
        self.assertEqual((ys.min(), ys.max()), (200, 244))
        d0 = cubes(ColorBlobConfig(cube_hues=GREEN_ONLY, dark_known=False), img)[0]
        self.assertLess(d0.area, d.area)  # without the extension the dark face is cut off

    def test_a_dark_colour_that_is_not_listed_is_not_accepted(self):
        img = table()
        img[200:240, 300:350] = bgr(79, 200, 50)
        self.assertEqual(len(cubes(ColorBlobConfig(cube_hues=((100.0, 12.0),)), img)), 0)  # blue only: dark green stays out

    def test_with_no_colour_list_dark_vivid_cool_pixels_are_accepted_too(self):
        """"Any vivid colour" mode used to miss a dark green brick entirely: the dark-pixel allowance needed a list."""
        img = table()
        img[200:240, 300:350] = bgr(79, 200, 50)
        self.assertEqual(len(cubes(ColorBlobConfig(), img)), 1)
        self.assertEqual(len(cubes(ColorBlobConfig(dark_known=False), img)), 0)

    def test_with_no_colour_list_dark_pale_or_warm_things_are_still_ignored(self):
        grey_green, dark_red = table(), table()
        grey_green[200:240, 300:350] = bgr(79, 70, 50)  # dark and not vivid: a shadow, a cable
        dark_red[200:240, 300:350] = bgr(178, 220, 50)  # warm: skin, the arm's wires
        self.assertEqual(len(cubes(ColorBlobConfig(), grey_green)), 0)
        self.assertEqual(len(cubes(ColorBlobConfig(), dark_red)), 0)

    def test_warm_colours_stay_on_the_strict_gates(self):
        """Dark red is the arm's cables and shadowed skin: it must not be added to a red brick's blob."""
        img = table()
        img[200:240, 300:340] = bgr(178, 220, 150)  # the red brick
        img[200:240, 340:380] = bgr(178, 220, 50)  # dark red right next to it (a cable)
        d = cubes(ColorBlobConfig(cube_hues=RED_ONLY), img)
        self.assertEqual(len(d), 1)
        self.assertAlmostEqual(d[0].area, 40 * 40, delta=120)  # just the brick, not brick + cable

    def test_tracking_a_dark_brick_end_to_end(self):
        from perception.tracking import SceneTracker

        img = table()
        img[200:240, 300:350] = bgr(79, 200, 50)
        tr = SceneTracker(ColorBlobDetector(ColorBlobConfig(cube_hues=GREEN_ONLY)))
        for _ in range(5):
            tr.update(img)
        self.assertEqual([t.key for t in tr.tracks], ["cube:1"])


class RelativeBrightnessTest(unittest.TestCase):
    """The brightness gate follows how bright the camera settings make the table (a locked exposure can leave the
    image darker than the fixed gate of 70 assumes)."""

    def dim_scene(self):
        img = np.full((H, W, 3), bgr(0, 8, 120), np.uint8)  # a dim table: V 120
        img[200:240, 300:350] = bgr(79, 150, 62)  # a green brick at V 62: under the fixed gate of 70
        return img

    def test_a_dim_brick_is_missed_until_the_table_brightness_is_learned(self):
        det = ColorBlobDetector(ColorBlobConfig(dark_known=False))
        img = self.dim_scene()
        self.assertEqual([d for d in det.detect(img).detections if d.cls.value == "cube"], [])
        self.assertAlmostEqual(det.learn_table_brightness(img), 120, delta=3)
        self.assertEqual(len([d for d in det.detect(img).detections if d.cls.value == "cube"]), 1)

    def test_a_bright_image_keeps_the_normal_gate(self):
        det = ColorBlobDetector(ColorBlobConfig(dark_known=False))
        img = np.full((H, W, 3), bgr(0, 8, 230), np.uint8)
        img[200:240, 300:350] = bgr(79, 150, 62)
        det.learn_table_brightness(img)
        self.assertEqual([d for d in det.detect(img).detections if d.cls.value == "cube"], [])  # still too dark: 62 < 70

    def test_learning_uses_the_roi_and_ignores_coloured_pixels(self):
        img = np.full((H, W, 3), bgr(0, 8, 200), np.uint8)
        img[:, : W // 2] = bgr(0, 8, 90)  # a dark half outside the ROI (a wall)
        img[200:240, 400:450] = bgr(0, 230, 255)  # a vivid object on the table
        det = ColorBlobDetector(ColorBlobConfig(roi=((0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0))))
        self.assertAlmostEqual(det.learn_table_brightness(img), 200, delta=3)

    def test_no_table_in_view_means_no_relaxation(self):
        det = ColorBlobDetector()
        det.table_value = 100.0
        self.assertIsNone(det.learn_table_brightness(np.zeros((H, W, 3), np.uint8)))
        self.assertIsNone(det.table_value)

    def test_calibrate_learns_it(self):
        from perception.tracking import SceneTracker

        det = ColorBlobDetector(ColorBlobConfig(dark_known=False))
        tr = SceneTracker(det)
        img = self.dim_scene()
        tr.calibrate(img, None)
        self.assertAlmostEqual(det.table_value, 120, delta=3)
        for _ in range(5):
            tr.update(img)
        self.assertEqual([t.key for t in tr.tracks], ["cube:1"])


class UnlistedColourTest(unittest.TestCase):
    def test_a_vivid_cube_shaped_blob_outside_the_colour_list_is_reported(self):
        img = table()
        img[200:240, 300:350] = bgr(62, 200, 150)  # green, shifted by the lighting: outside 79 +- 14
        det = ColorBlobDetector(ColorBlobConfig(cube_hues=((79.0, 14.0),)))
        self.assertEqual([d for d in det.detect(img).detections if d.cls.value == "cube"], [])
        self.assertEqual(len(det.unlisted), 1)
        self.assertAlmostEqual(det.unlisted[0][0], 62, delta=2)

    def test_listed_colours_and_non_cubes_are_not_reported(self):
        img = table()
        img[200:240, 300:350] = bgr(79, 200, 150)
        det = ColorBlobDetector(ColorBlobConfig(cube_hues=((79.0, 14.0),)))
        det.detect(img)
        self.assertEqual(det.unlisted, [])
        thin = table()
        thin[200:204, 100:400] = bgr(62, 200, 150)  # a sliver
        det.detect(thin)
        self.assertEqual(det.unlisted, [])


class GlareTest(unittest.TestCase):
    def glossy(self):
        img = table()
        img[200:240, 300:340] = bgr(178, 220, 150)  # a red brick ...
        img[212:226, 312:326] = bgr(0, 10, 250)  # ... with a white specular highlight (196 px)
        return img

    def test_a_highlight_inside_a_brick_is_filled(self):
        cfg = ColorBlobConfig(cube_hues=RED_ONLY)
        d = cubes(cfg, self.glossy())[0]
        self.assertTrue(d.mask[219, 319])  # the highlight is part of the brick
        plain = table()
        plain[200:240, 300:340] = bgr(178, 220, 150)
        self.assertAlmostEqual(d.area / cubes(cfg, plain)[0].area, 1.0, delta=0.02)  # as big as the brick without a glint
        off = cubes(ColorBlobConfig(cube_hues=RED_ONLY, fill_holes=False), self.glossy())[0]
        self.assertFalse(off.mask[219, 319])

    def test_a_big_gap_is_not_a_highlight_and_stays_open(self):
        img = table()
        img[200:240, 300:340] = bgr(178, 220, 150)
        img[205:235, 305:335] = bgr(0, 10, 250)  # a 900 px hole: a ring, not a brick with a glint
        cfg = ColorBlobConfig(cube_hues=RED_ONLY, max_hole_frac=0.001)
        found = [d for d in ColorBlobDetector(cfg).detect(img).detections if d.cls.value == "cube"]
        self.assertTrue(all(not d.mask[220, 320] for d in found))

    def test_a_gap_touching_the_edge_is_not_filled(self):
        img = table()
        img[200:240, 300:340] = bgr(178, 220, 150)
        img[200:214, 316:330] = bgr(0, 10, 250)  # a bite out of the rim, open to the table
        d = cubes(ColorBlobConfig(cube_hues=RED_ONLY), img)
        self.assertTrue(all(not x.mask[205, 322] for x in d))


if __name__ == "__main__":
    unittest.main()
