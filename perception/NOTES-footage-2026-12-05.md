# Notes from the first real D415 footage (2026-12-05)

Source: screen recording of `camera_preview.py` ("color | depth" window), ~11 s, 36 fps, left on the
Desktop (`Screen Recording 2026-12-05 at 01.23.45.mov`, not in the repo). It is a **screen capture**, not
a raw stream, so: colour is compressed/rescaled, depth is a jet colour map (not metres), and glare/clipping
conclusions are unreliable. To reuse it, crop the colour pane: `frame[132:851, 113:1392]` (~1280x720).
Ran `ColorBlobDetector` + `SceneTracker` over every 5th frame of the crop (about 7 fps).

## What the scene looks like (differs from the tuning photo)

- Camera sits at the table edge, oblique view across the table. Strong perspective, bowls are ellipses,
  bricks are only ~50-80 px wide in 1280x720, the SO-101 base is at the far right, partly out of frame.
- Three bowls: **orange, cyan, lavender**. Bricks: 2 red, 2 blue, 1 green (Duplo 2x2).
- Clutter on the table that is not a cube: dark translucent case, headphones, laptop (silver + black
  keyboard), multitool, screwdriver, pistol-grip tool, cables, tripod, yellow bottle, dark-blue tape roll,
  a checkerboard/ArUco-style card (top centre).
- People move bricks by hand while the white SO-101 arm is held/moved at the right edge. Sequence:
  hand reaches in, carries a red brick, drops it in the cyan bowl, hand leaves. Good test clip for
  OCCLUDED -> HELD -> IN_BASKET.

## What worked

- Orange bowl, cyan bowl, all 5 bricks found with the plain HSV detector, no retuning.
- Red brick that was carried by a hand kept its id and ended up `IN_BASKET` (container = cyan bowl).
- Static bricks never changed id. The blue brick at the bottom edge was stable all clip.
- Depth shows hands/arms clearly as much closer than the table (cyan/green vs orange), so a "closer than
  table plane" occluder mask should work. Bowls show as rings; a brick in the cyan bowl is a small bump.

## Problems found (ordered by importance)

1. **Lavender bowl is not detected.** HSV measured H=123 S=70 V=180, below the S>120 gate. The table is
   S~5-25, so there is room for a lower gate for basket candidates (try S>45 plus a big-area/ellipse filter).
2. **Skin and the arm trigger false tracks.** Hand skin is H~10 S~150 V~120, i.e. inside the saturated-colour
   gate and close to the orange bowl hue (H=7). The arm's orange servo part and red cables also fire. Seen:
   `cube:6`, `cube:7` and a skin-shaped "basket:3" in the top-right corner. Fix: reject blobs that overlap a
   depth-closer-than-table mask or the arm region, and use a skin/arm exclusion zone from joint states.
3. **Static colourful clutter becomes a cube.** The yellow bottle (top-left) was `cube:1` for the whole clip.
   Fix: restrict to a table ROI (polygon or depth plane band), and ignore objects taller than a brick.
4. **Blue bricks vs cyan bowl are close in hue** (bowl H=96, bricks H=100-102, both S>250). Works today only
   because of the area split. A blue brick lying inside the cyan bowl will merge with the bowl, and the
   hue-gap split will be marginal. Use depth (bump over the bowl floor) or edge/brightness to split.
5. **Specular rim of the cyan bowl** produced a thin sliver detected as `cube:8` (`IN_BASKET`) at frame 300.
   Needs a min width/area filter and a "not on the bowl rim ellipse" check. This is the glare the antiglare
   work is meant to remove.
6. **Two same-colour cubes (2 red bricks) are in the scene**, so the "colour is identity" assumption is
   exercised for real. It held here only because the second brick never left the table. Test a swap clip
   (hide both, move one) and decide the behaviour, e.g. keep both ids and match by nearest position.
7. **Dark pixels as the occluder estimate is wrong for this scene.** The black case, headphones, keyboard
   and cables are always dark, so anything near them would be flagged OCCLUDED. Occluders should be
   "changed vs. empty-table background" or "depth closer than the table", not darkness.

## Other observations

- No real glare in this clip: table V~160, only 0.01% of pixels above V=250. The table is not clipping at
  this exposure. Antiglare must be validated on bowls (glossy rims) and with a real second camera view;
  collect a clip with a lamp or window reflection on the bowls.
- Depth has holes (black) on the laptop edge, cable strip and dark objects. Never trust depth == 0.
- A checkerboard/ArUco-like card is visible top centre. It is far and small in the image, but a bigger
  marker on the table plane would give the homography the README lists as TODO.
- Metric table-plane coordinates would help: perspective makes a pixel gate at the far end of the table
  about 3x less sensitive than at the near end.

## Next footage to record

- Raw frames via `RealSenseSource` / `camera_selftest.py` (colour 1280x720 + metric depth), not a screen capture.
- Same-colour swap, brick hidden under a hand then moved, brick dropped in the wrong bowl, arm carrying a brick.
- A lamp-lit glossy bowl for glare; a second camera at a different angle.
