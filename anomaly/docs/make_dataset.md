# make_dataset.py - build an Anomalib dataset from a video of a cube

`scripts/make_dataset.py` turns a video of a cube into the folder Anomalib trains on. You film the cube, run one command,
look at one picture, and train.

```bash
cd anomaly
.venv/bin/python scripts/make_dataset.py --video my_cube.mp4 --colour green --out data/green_cube
```

```
data/green_cube/
  good/          training crops, normal only
  test_good/     held-out normal crops (to measure false alarms)
  manifest.json  settings, counts and warnings per video
  preview.jpg    contact sheet of random training crops  <- open this before you train
  defect/        yours: real defective crops go here (not written by this tool)
```

Only `numpy` and `opencv` are needed for this step (`pip install numpy opencv-python-headless`); Anomalib is only needed
for `train.py` / `score.py`.

## 1. Filming the video

Anomalib learns what "normal" looks like from these crops, so **the video must show everything normal can look like**.

- **One cube in view, plain background** (the white table is ideal). Bowls, other bricks and big coloured objects confuse
  the colour detector - see "Several objects" below.
- **Show every pose** the robot will meet: lying flat, on its side, upright, rotated, near and far from the camera.
  Turn it by hand slowly, put it down and pick it up. 1-3 minutes is plenty.
- **Show the real conditions**: the same camera, height and angle as at the station, the real lighting, and also the
  arm/gripper or a hand holding it. Normal cubes that were never seen (a new angle, a hand in the way) get flagged as defects.
- **Keep it in focus** and avoid fast shaking. Blurred frames are dropped automatically but you lose coverage.
- **Only good cubes.** One defective cube in the "good" video teaches the model that the defect is normal.
- One colour per video. Several videos of the same cube (different light, different days) can go into one dataset:
  `--video a.mp4 b.mp4`.

## 2. What the tool does

1. **Finds the cube** in about 6 frames per second (`--sample-fps`): pixels of the chosen colour (HSV hue, saturation
   above `--min-sat`), cleaned up, largest blob wins. `--colour auto` takes the most common saturated hue in the video.
2. **Cuts the crop.** Default `--crop tight` (see `cube_crop.py`): segments the brick by colour in a window around the
   blob, fills holes enclosed by the brick (glare spots, marks), crops to its bounding box plus `--margin` (6 %), resizes to
   `--size` (224) px and paints **everything outside the brick grey (127)**. The white gripper, a hand, the table and bowls
   never reach the model. `--crop loose` is the old square of `--pad` (2.2) x sqrt(blob area) with the background left in.
   Frames where the brick touches the border, or has no mask, are dropped (`no mask` in the printout).
3. **Rejects bad frames**, counted in the printout and in `manifest.json`:
   - `no cube` - nothing of that colour; `at edge` - the blob touches the frame border (cut off);
   - `area outliers` - much smaller than usual (half hidden by a hand) or much larger (merged with something);
   - `blurred` - much less sharp than the typical crop (`--min-sharp`);
   - `duplicates` - almost identical to the previous kept crop (`--min-diff`); a cube sitting still gives one crop, not 200.
4. **Splits by time blocks**: the video is cut into `--block-s` (4) second blocks and every `--test-every`'th (5th) block
   goes to `test_good/`, the rest to `good/`. Neighbouring frames are almost identical, so a random per-frame split would
   put near copies of training images into the test set and hide real problems. Blocks are interleaved, not "the last
   20 %", because poses change during a video: if the upright brick appears only at the end, it would be held out entirely
   and every upright crop would look like an anomaly.
5. **Writes** the images (`<video name>_<seconds>s.png`), `manifest.json` and `preview.jpg`, and prints warnings.

## 3. Colours

`--colour red|orange|yellow|green|blue|purple|pink`, `auto`, or a number (OpenCV hue 0-179, e.g. `--colour 78`).
`--hue-tol N` widens or narrows the accepted range. `--min-sat` (default 90) is how colourful a pixel must be; lower it
(60) for a dull cube, raise it (130) if the table or shadows are picked up.

`auto` prints the hue it chose. It picks the most common saturated colour, which is the cube **only if the cube is the
main coloured thing in the video**. If the printout shows a wrong hue, pass the colour explicitly.

## 4. Several objects, bowls, other cubes

The colour detector keeps the largest blob of the colour, so with several same-coloured objects it can jump between them,
and a big coloured bowl can win over a small cube. Two ways out:

- **`--roi X0 Y0 X1 Y1`** (fractions of the frame, 0-1): search only in that part, e.g. `--roi 0.3 0.4 0.9 1.0`.
- **Use the perception tracker** (recommended when several cubes are in view). It gives every cube a persistent id, and
  the dataset tool takes the position of one id from the recording:

  ```bash
  .venv/bin/python scripts/make_dataset.py --video ../perception/recordings/rec_..._raw.mp4 --key cube:1 --out data/cube1
  ```

  `<rec>_tracks.jsonl` is found next to `<rec>_raw.mp4` (or pass `--tracks file.jsonl`). Only frames where the tracker
  really sees that id are used (not predictions). Colour options are ignored in this mode.

The tool warns when the detected blob covers more than 4 % of the frame, or touches the border in over 30 % of frames:
that nearly always means it locked onto a bowl or the table.

## 5. Check the result, then train

1. Open `preview.jpg`: only the brick should be visible, on grey, filling the crop; no gripper, hand or bowl pixels. If a
   white arm part is still inside the brick outline, the colour mask is too loose (raise `--min-sat`).
2. Check the counts: aim for **100+ training crops** that cover all poses. Fewer -> film more, or lower `--min-diff`.
3. Train and score:

   ```bash
   .venv/bin/python scripts/train.py --data data/green_cube --model padim
   .venv/bin/python scripts/score.py --ckpt runs/green_cube_padim/model.ckpt --model padim \
       --images data/green_cube/test_good data/green_cube/defect --out outputs/padim
   .venv/bin/python scripts/montage.py --overlays outputs/padim      # outputs/padim/summary.png
   ```

   If `defect/` is empty, `train.py` makes fake defects from `test_good/` (smoke test only). Replace them with real
   defective crops (made with the same tool from a video of a defective cube, using `--out data/x --test-every 0`, then copy
   `good/*` into `data/green_cube/defect/`) as soon as you have some.

## 6. Use the same crop recipe at inference

Anomalib compares new crops with what it saw. If live crops are framed differently (tighter, different size, different
colour order) scores become meaningless. `crop_square` in `make_dataset.py` is the recipe; import it in the live pipeline:

```python
import sys; sys.path.insert(0, "anomaly/scripts")
from make_dataset import Detector, COLOURS
from cube_crop import cube_mask, tight_crop, zone_for_crop, zone_score

det = Detector(*COLOURS["green"])
hit = det.find(frame_bgr)                      # (cx, cy, area, touches_border) or None
if hit:
    mask = cube_mask(frame_bgr, hit[0], hit[1], hit[2], det.hue, det.tol, det.min_sat)
    if mask is not None:
        crop, _ = tight_crop(frame_bgr, mask, size=224, margin=0.06)   # use the dataset's size / margin
        # ... run the model on `crop` -> anomaly map `amap`, then decide on the centre zone only:
        score = zone_score(amap, zone_for_crop(crop, 0.3))
```

The settings used for a dataset are in its `manifest.json`. With the perception tracker, pass the track's centre and
blob area to `crop_square` instead of using the detector.

## 7. Options

| option | default | meaning |
| --- | --- | --- |
| `--video` | required | one or more videos |
| `--out` | `data/cube` | dataset folder (replaced on each run unless `--append`) |
| `--colour` / `--hue-tol` / `--min-sat` | auto / by colour / 90 | which pixels are the cube |
| `--roi X0 Y0 X1 Y1` | whole frame | search region, fractions 0-1 |
| `--key` / `--tracks` | off | take the position from a perception recording |
| `--crop` | tight | `tight` (brick only, grey background) or `loose` (old square crop) |
| `--shape` | hull | `hull` or `quad` (enclosing quadrilateral, the brick is about a parallelogram; use for pale bricks such as cream; falls back to the hull for non-quad outlines) |
| `--no-pale` | off | hull mode: keep pale unsaturated pixels in hull corners (the rule exists to keep a white arm out) |
| `--no-hull` | off | do not infer the brick silhouette (convex hull of the colour mask) |
| `--min-solidity` | 0.75 | tight crop: drop frames whose raw colour mask is less convex than this |
| `--margin` | 0.06 | tight crop: border around the brick, fraction of its size |
| `--size` / `--pad` | 224 / 2.2 | crop size in px / loose crop side relative to the cube |
| `--sample-fps` | 6 | frames examined per second of video |
| `--min-area` / `--max-area` | 0.45 / 2.2 | accepted brick area as a multiple of the median. A brick held up close to the camera (its bottom side) is big: raise `--max-area` if those frames are dropped |
| `--min-sharp` | 0.3 | blur filter (fraction of median sharpness; 0 = off) |
| `--min-diff` | 4.0 | duplicate filter (mean pixel difference on a 32x32 thumbnail; 0 = off) |
| `--max-images` | 600 | cap per video, spread evenly in time |
| `--keep-edge` | off | keep blobs touching the frame border |
| `--split` | block | `block`: every Nth time block of each video is held out. `video`: every Nth whole video (episode) is held out - use with many episodes, it is the stricter test |
| `--block-s` / `--test-every` | 4 / 5 | split block length / every Nth block held out (0 = no held-out set) |
| `--append` | off | add to an existing dataset instead of replacing it |

## 8. Troubleshooting

| symptom | cause / fix |
| --- | --- |
| `no usable crops` | wrong colour, or cube too small / too pale. Try `--colour <name>`, `--min-sat 60`; the error lists what was rejected |
| preview shows a bowl or the table | blob warning; use `--colour`, `--roi`, or `--key` with a perception recording |
| preview shows two different objects | several same-colour objects; use `--roi` or the tracker |
| very few crops | many rejects (see counts): film longer / more movement, lower `--min-diff` or `--min-sharp` |
| every normal test crop is flagged later | training video lacked those poses/lighting; film them and rebuild |
| `ModuleNotFoundError: cv2` | `pip install opencv-python-headless numpy` |

## 9. Tests

```bash
cd anomaly && .venv/bin/python -m unittest discover -s tests -v
```

The tests build small synthetic videos (a coloured square on a white table), so they need no real footage.
