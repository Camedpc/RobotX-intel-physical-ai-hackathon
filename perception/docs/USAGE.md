# Using the perception app

How to install, run, set up and use it, feed the VLA, and understand a recording afterwards. For how it works inside see
[ALGORITHM.md](ALGORITHM.md).

## 1. Install

Python >= 3.10 with `numpy` and `opencv-python`. The RealSense also needs `pyrealsense2`.

```bash
cd perception
uv pip install -e .                    # or: pip install numpy opencv-python
uv pip install -e ".[realsense]"       # adds pyrealsense2
```

Without installing, run everything with `PYTHONPATH=src` from the `perception` folder.

**Check that it works (no camera needed):**

```bash
PYTHONPATH=src:tests python -m unittest discover -s tests      # 287 tests, ~13 s
```

**RealSense on macOS.** The verified setup is a D415 (firmware 5.15.1.55) on a **USB 3 cable** with the unofficial
`pyrealsense2-macosx` 2.56.5 wheel and Python 3.13. macOS needs **root** for the USB access (without it librealsense crashes instead
of raising), so run the camera scripts with `sudo env PYTHONPATH=...` (`env` keeps the variable through `sudo`). Quick hardware
check:

```bash
sudo .venv/bin/python perception/scripts/camera_selftest.py --out /tmp/rs     # headless, saves snapshots
```

## 2. Start the live app

```bash
sudo env PYTHONPATH=<repo>/perception/src <venv>/bin/python <repo>/perception/scripts/live_app.py
```

Useful options (all optional):

| Option | What it does |
| --- | --- |
| `source` (positional) | `realsense` (default), `realsense:<serial>`, a video file, or a webcam index |
| `--lock-camera` | RealSense: freeze exposure / gain / white balance at what the auto modes chose after ~1.5 s |
| `--exposure US --gain G --white-balance K` | RealSense: fixed values instead (locks the camera) |
| `--roi PATH`, `--colours PATH`, `--selection PATH` | where the ROI, the colour list and the VLA selection are stored (defaults next to the package: `roi.json`, `colours.json`, `selection.json`) |
| `--out-dir DIR` | where recordings go (`recordings/`) |
| `--mask grey` or `--mask black` | background of the masked feed |
| `--width/--height/--fps` | RealSense stream (default 1280x720 at 30) |
| `--no-hackathon` | generic colour settings instead of the red/blue/green preset |
| `--max-width N` | scale the window down to this width |

A video file works too, e.g. `live_app.py clip.mp4` (no depth, nothing to lock).

## 3. First-time setup (every time the camera or the lighting changes)

1. **Place the camera and the lamps.** Any angle works, including low and sideways. Avoid a lamp that glares straight into the lens.
2. **Draw the ROI** (`Draw ROI [O]`): click the corners of the *table* area, Enter or right-click to finish. This matters most for low
   angles: without it the wall and shadows merge into one blob. A saved ROI belongs to one camera pose: **redraw it whenever the
   camera moves.**
3. **Check the colours** (`Colours [K]`): the three listed colours should match your bricks. A brick whose colour is not listed shows an
   orange hint ("press Add colour [A] and click it"). If a saved `colours.json` has old values, press *Reset to the default colours*.
4. **Lock the camera** (`Camera [L]`, or start with `--lock-camera`) once the picture looks right. This stops auto exposure and white
   balance from changing every colour when the white arm moves in. Press again for auto; lock again if the room lighting changes.
5. **Calibrate** (`Calibrate [C]`) with the table clear of hands and the arm parked; bricks and bowls may stay on the table. It fits the
   depth table plane inside the ROI, learns the table's brightness, widens the colour bands to the bricks it sees, and restarts tracking.
   The message bar tells you what it did (and if depth fell back to colour-only).
6. Every cube should now carry a number and every bowl a `B<n>` tag. If nothing is detected, a red banner says why (section 9).
7. **Record** (`Record [R]`) a run when you want to analyse it later; press again to stop.

## 4. Controls

| Control | What it does |
| --- | --- |
| cube numbers | every cube gets a big number badge (its id), coloured by state: green visible, orange hidden, red moved away, magenta held, cyan in a basket. Bowls are tagged `B1`, `B2`... |
| click an object (or press `1`-`9` for a cube) | cycles it **normal -> focus -> hidden -> normal** (section 6) |
| `Record` `[R]` | save `rec_<time>_raw.mp4`, `_tracked.mp4`, `_masked.mp4` plus the depth frames and logs (section 7) |
| `Draw ROI` `[O]` / `Clear ROI` | draw / remove the table polygon. While drawing: Enter or right-click finishes, Backspace undoes, Esc cancels |
| `Calibrate` `[C]` | see step 5 |
| `View` `[V]` | Tracking / Masked / Split |
| `Mask` `[M]` | grey or black background in the masked view |
| `Colours` `[K]` | open the colours panel (next section) |
| `Add colour` `[A]` | learn a new colour: click the middle of an object (`Esc` cancels) |
| `Camera` `[L]` | lock / unlock exposure and white balance (RealSense only) |
| `Reset` `[X]` | clear every focus / hidden mark |
| `Quit` `[Q]` | quit |

The status bar shows `display fps | tracker ms (Hz) | follow ms`. Typical: 25-30 fps, tracker 20-45 ms, follow 1-2 ms.

### The colours panel (`Colours [K]`)

Lists every colour the detector accepts as a cube: swatch, hue +- tolerance, and how many cubes match it now.

| Control | What it does |
| --- | --- |
| `-` / `+` on a row | narrow / widen that colour's tolerance by 2 (3..20). Widen if a brick drops out in shadow, narrow if it grabs something else |
| `x` on a row | remove the colour (any, including the built-in ones) |
| `+ Add colour` | click an object: its dominant hue is added with a suggested tolerance. Refused if too pale, already listed, or a click on the table; warns if it is within 15 hue units of a listed colour (ids can swap), near a bowl colour, orange/yellow, or borderline saturated |
| `Accept any vivid colour` | no whitelist: every vivid cube-shaped blob is a cube (clutter may show up: keep the ROI tight) |
| `Reset to the default colours` | back to the preset |

The list is saved to `colours.json` on every change and loaded at the next start.

## 5. What the three views show

- **Tracking**: the camera image with every track outlined, numbered and coloured by state. Hollow boxes are tracks that are hidden or
  moved, drawn at their remembered spot.
- **Masked**: the feed for the VLA (next section).
- **Split**: both side by side.

## 6. Feeding the VLA

The **masked** image is what the VLA should look at. Click objects to choose what it sees:

| Marks | Masked image |
| --- | --- |
| nothing | everything in colour |
| only *hidden* objects | everything in colour except the hidden ones (greyed / blacked out) |
| any *focused* object | only the focused objects in colour; hidden ones stay out even inside a focused bowl |

*Focus* shows a yellow ring, *hidden* a red slash and "masked out". Any number of objects can be in either state. Hidden objects are
still tracked, so un-hiding one needs no re-detection. A selected cube that has been forgotten (5 s unseen) is dropped from the
selection because its number can go to another cube.

A cube the VLA is handling is **kept in the feed**: it is followed by colour on every frame and re-found if it is lifted, grasped or
half hidden (for up to 3 s after the tracker loses it).

**The contract**: every change is written atomically to `selection.json` (`--selection PATH`):

```json
{"mode": "focus", "focus": ["cube:1", "basket:3"], "hidden": ["cube:2"], "updated": 1796438458.58}
```

`mode` is `"focus"` (only `focus` is shown) or `"all_but_hidden"`. **In code**, inside the same process:

```python
app.latest_masked          # newest masked frame (BGR), when it was rendered
app.sel                    # perception.tracking.Selection: cycle(key), shown(live_keys), keep_keys(), to_dict()
```

`render(frame, tracks, keep, mode, hide=...)` in `perception.tracking` makes the masked image from any tracks. Not built yet: a virtual
camera to stream the masked feed to Physical AI Studio.

## 7. Recording and analysing a run

`Record [R]` writes, next to the three videos (`rec_<time>_raw|tracked|masked.mp4`):

| File | Content |
| --- | --- |
| `_events.log` | **read this first**: one line per decision (new id, id reclaimed and why, state change, forgotten, bowl pieces merged, detection ignored, your clicks, colour and camera changes) with the video time |
| `_tracks.jsonl` | one line per tracker update: times, tracker ms and latency, every track (state, position, area, hue, container), events, selection |
| `_depth/NNNNNN.png` | the depth the tracker got for update N (16-bit PNG, millimetres) |
| `_meta.json` | frame size, fps, ROI, colour list, all settings, camera settings, counters |
| `_calib_color.png`, `_calib_depth.png` | the frame the tracker was calibrated on |

Press Calibrate first and Record right after, so a replay starts from the same state. Recordings go to `recordings/` (ignored by git).

Three tools, all run from `perception/`:

```bash
# 1. One-page report from the log alone (instant): timing, ids issued, one line per track, decisions, selection, FLAGS
PYTHONPATH=src python scripts/analyze_recording.py recordings/rec_<time>

# 2. Replay the run through the tracker (same frames, depth, calibration, timestamps) and print every decision event
PYTHONPATH=src python scripts/replay_recording.py recordings/rec_<time>

# 3. Reliability numbers: dropouts, detection rate, id churn, flapping - optionally against other settings
PYTHONPATH=src python scripts/eval_recording.py recordings/rec_<time>
PYTHONPATH=src python scripts/eval_recording.py recordings/rec_<time> --baseline min_cube_fill=0.6,max_cube_aspect=2.0
```

`eval_recording.py` uses today's defaults (only the ROI and the colour list come from the recording); `--stored` reproduces the live run's
own settings, `--set k=v,...` overrides detector settings, `--limit N` uses only the first N seconds, `--no-adapt` skips widening the colour
bands at calibration. `replay_recording.py` shows where the replay differs from the live log: after a code change those differences are
the effect of the change on the real moment it was made for.

**Reading the FLAGS of `analyze_recording.py`:**

| Flag | Meaning | Look at |
| --- | --- | --- |
| `LATE-ID` | an id was born after the first 3 s: a new object, a split-off piece, or a lost id re-issued | the NEW line in `_events.log`, then the video at that time |
| `OVERSIZE` | a "cube" several times a brick's size: a bowl piece or the arm | the video; check the ROI and colours |
| `SHORT` | an id that lived under 3 s | usually a flicker or a fragment |
| `JUMP` | a track moved > 120 px in one update | a re-claimed or swapped id |
| `FLAPPING` | >= 6 state changes in 10 s | a brick under the arm's shadow or glare |
| `BOWL-OUT` | a bowl undetected for 3 s | arm or lighting at that time |
| `CHURN` | more ids issued than objects ever alive | ids are being burned: see the events |
| `TIMING`, `DEPTH`, `LATENCY` | stalled updates; dropped depth frames; tracker result on average > 80 ms old | the machine / disk / `detect_width` |

## 8. Using the library from Python

```python
from perception.sources import open_source
from perception.tracking import (ColorBlobConfig, ColorBlobDetector, SceneTracker, FastLocator,
                                 Selection, load_roi, render)

cfg = ColorBlobConfig.hackathon()             # red / blue / green bricks, orange / cyan / lavender bowls
cfg.roi = load_roi("roi.json")                # the table polygon (scripts/pick_roi.py or the live app)
tracker = SceneTracker(ColorBlobDetector(cfg))
follower = FastLocator()                      # per-frame outlines + keeps lifted cubes in the feed
sel = Selection()
sel.set("cube:1", "focus")

with open_source("realsense", width=1280, height=720, fps=30) as src:
    for k, frame in enumerate(src):           # Frame: .color BGR uint8, .depth float32 metres (or None), .timestamp seconds
        if k == 30:
            tracker.calibrate(frame.color, frame.depth)         # clear table, once
        tracks = tracker.update(frame.color, depth=frame.depth, t=frame.timestamp)   # slow part: identity
        tracks = follower.refine(frame.color, tracks)           # cheap part: outlines on THIS frame
        masked = render(frame.color, tracks, sel.keep_keys(), "grey", hide=sel.hidden)
        for e in tracker.events:                                # why the tracker did what it did
            print(e["kind"], e["key"], e["info"])
```

Notes: `tracker.update(..., t=seconds)` takes the frame time (replays pass video time). Run the tracker on a worker thread as the live
app does (`perception.app.Worker`) if the display must not wait for it. Scripts that used a `RealSenseSource` must end with
`exit_cleanly(code)` (macOS shutdown workaround). `gripper_xy` and `occluders=` can be passed to `update()` if the arm's joint states are
available. Other useful calls: `tracker.swap_ids("cube:1", "cube:2")` (fix a wrong guess between same-colour bricks),
`tracker.reset()`, `Palette` for the colour list.

## 8b. Cubes left in the plate

`perception.plate` answers "is there still something to pick from the initial (lavender) plate?" from the overhead camera. It does
not need the tracker. The number is approximate by design (two same-coloured bricks side by side may count as one); what is
reliable is **zero versus not zero**.

```python
from perception.plate import PlateCounter

counter = PlateCounter()                       # one per camera stream; keeps the plate position and a short history
res = counter.update(frame.color, frame.depth) # depth (metres) is optional: it ignores a cube lifted above the plate
res.count        # the stable count (use this); res.raw_count is this frame alone
res.has_cubes    # plate found and at least one cube in it  -> keep picking
res.is_empty     # plate found, nothing in it, and the last clear frames agree -> stop / switch
res.reliable     # False while the arm or a hand covers the plate (count is then the last clear one)
res.settled      # the recent clear frames agree with `count`
res.cubes        # this frame's pieces: centroid, bbox, hue, area share
```

One image, no memory: `count_cubes_in_plate(img)`. Draw the result on a frame: `draw_plate(img, res)`.

How it decides: the plate is the biggest pale lavender blob (found once and kept; `counter.relocate()` searches again, and it also
searches again by itself after ~1.5 s if nothing plate-like is left where the plate was). Inside it, strongly saturated pixels are
cubes, split by colour and by shape. If your plate is another colour, or the search picks the wrong thing, give it a polygon:
`PlateConfig(plate_roi=load_roi("plate_roi.json"))` (same normalised format as `roi.json`); other limits are in `PlateConfig`.
Cost: ~10 ms per frame at any resolution.

- **Live app**: the top-right corner of the tracking view shows `Cubes in plate: N` (`Plate is EMPTY` at zero, `(arm in the way)`
  while the arm covers the plate) and outlines the plate. It counts every 3rd frame. `Calibrate [C]` makes it find the plate again;
  `--no-plate` turns it off, `--plate-roi PATH` sets the plate by hand.
- **Command line**: `python scripts/count_plate.py frame.jpg | clip.mp4 | realsense [--show] [--save out.jpg]` prints the count and exits
  with 0 = cubes left, 1 = empty, 2 = plate not found.

Verified on the 11 recorded overhead episodes (3-5 bricks each): the stable count never flickered and never read zero while bricks
were there; with the bricks painted out of a real frame it read zero.

## 8c. Cubes in the work area (stop when there are several)

`perception.workarea` counts the cubes in the middle of the table where the robot works. One cube there is normal (the one being
inspected and sorted); more than `max_cubes` (default 1) means the manipulator should stop.

```python
from perception.workarea import WorkAreaConfig, WorkAreaCounter
from perception.tracking import load_roi

area = WorkAreaCounter(WorkAreaConfig(area=load_roi("work_area.json")))   # max_cubes=1 by default
for frame in source:
    res = area.update(frame.color)
    if res.too_many:        # the stop signal: > max_cubes cubes in the area, for 3 frames in a row
        robot.stop()        # it releases only after 8 frames at or below the limit
    res.count               # stable number of cubes in the area; res.raw_count is this frame alone; res.cubes their boxes
```

One image, no memory: `count_cubes_in_work_area(img)` (`too_many` is then just `count > max_cubes`).

**Set the area for your camera.** It is a polygon in normalised image coordinates; the built-in default is only a guess for a front
view of the table. Click around the middle of the table with

```bash
python scripts/pick_roi.py realsense --out work_area.json
```

(`sudo env PYTHONPATH=...` for the RealSense on macOS, as for the other camera scripts). A cube counts when its centre is inside
the polygon. Keep the polygon off the plates.

How it decides: vividly coloured pieces over the whole frame are split by colour; pieces far bigger than a cube (the orange and cyan
plates) and thin ones (the arm's red cables) are dropped; the rest are counted if their centre is in the area. A dark green cube
and a pale cream one are both found. Cost: ~8 ms per frame.

- **Live app**: under the plate counter, `Work area: N cube(s)` with the area outlined and a box on every cube; above the limit it
  turns into a red `STOP: N cubes in the work area`. It runs on every 2nd frame. `--work-area PATH` (default `work_area.json` next
  to the package, if it exists), `--max-cubes N`, `--no-work-area`. In code: `app.work_area.too_many`.
- **Command line**: `python scripts/count_work_area.py frame.jpg | clip.mp4 | realsense [--work-area work_area.json] [--max-cubes N]
  [--show] [--save out.jpg]`; exit code 0 = fine, 1 = too many.

Known limits: two cubes of the **same colour touching** count as one (shape cannot tell them from one long brick; a pair of different
colours is split); a cube lying on a plate of almost the same hue as itself (red on the orange plate) is not seen; a cube fully
hidden by the arm is not counted. On the 11 recorded episodes it reads exactly one cube in every frame; with a second brick pasted
in (apart or touching) it reads two and raises the stop signal.

## 9. Troubleshooting

| Symptom | Likely cause and what to do |
| --- | --- |
| **Nothing is detected, even the bowls**, red banner "Depth: N object(s) dropped as 'too tall'" | the depth table plane is wrong (a wall bigger than the table). Draw the ROI on the table, press Calibrate. If it still happens the tracker switches heights off by itself after 8 updates (`DEPTH-OFF` in the events) |
| Nothing is detected and **no banner**; one huge blob | no ROI, or the ROI is from another camera pose. Redraw it |
| A brick is not recognised; orange hint "A vivid object is not in the colour list" | its colour shifted (lighting, camera lock). Press Calibrate with it on the table, or `Add colour [A]` and click it, or `Reset to the default colours` |
| A brick is ragged or flickers in shadow | widen its colour (`+` in the panel) or Calibrate; lock the camera so shadows are the only change |
| A brick is lost while lifted | it is followed for 3 s by colour; if it is fully inside the gripper nothing of it is visible. Raise `FollowConfig.reacquire_s` for longer |
| Ids change after a pick-up | read `_events.log` around that time (`RECLAIM` / `NEW` / `FORGOT`); a brick away from the table more than 5 s is forgotten by design (`forget_after_s`) |
| Ghost bowls (`B2`, `B3` "moved") after moving the camera | press Calibrate: it restarts tracking; a "moved" bowl is also dropped once a same-colour bowl is tracked elsewhere |
| `Camera: fixed` greyed out | the source is a video, webcam or a device without an adjustable colour sensor |
| Camera error at start (macOS) | run with `sudo env PYTHONPATH=...`; use a USB 3 cable; close realsense-viewer; unplug and replug |
| Sluggish display | lower `--fps`, `--max-width`, or `ColorBlobConfig.detect_width` (640); the status bar shows where the time goes |

## 10. Other scripts

| Script | Purpose |
| --- | --- |
| `scripts/live_app.py` | the live app described above |
| `scripts/track_demo.py <source> [--hackathon] [--calibrate] [--roi roi.json] [--keep cube:3 basket:1] [--show] [--out DIR]` | run the tracker on an image, video or the RealSense and save/show the masked result |
| `scripts/render_tracking_video.py <video> --hackathon --roi roi.json --out out.mp4` | render a tracked + masked video with a per-track state timeline from a plain video (colour only) |
| `scripts/pick_roi.py <source> --out roi.json` | click the table on one frame and save the ROI polygon |
| `scripts/camera_selftest.py`, `scripts/camera_preview.py` | RealSense hardware check and a live colour + depth preview (need `sudo` on macOS) |
| `scripts/count_plate.py <source>` | cubes left in the lavender plate (section 8b) |
| `scripts/count_work_area.py <source>` | cubes in the work area; exit code 1 = too many, stop (section 8c) |
| `scripts/analyze_recording.py`, `replay_recording.py`, `eval_recording.py` | section 7 |

## 11. Tests

`PYTHONPATH=src:tests python -m unittest discover -s tests` runs 287 tests without a camera or a window: the detector and tracker on
synthetic scenes, the live app's clicks and keys driven in code, a fake RealSense driver, record / replay / analysis round trips, and a
real low-angle frame (`tests/fixtures/sideways_view.webp`). The real hardware path is exercised by using the app.
