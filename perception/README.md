# perception

Two algorithms for the Intel Physical AI hackathon (SO-101 sorting task):

1. **Tracking** (`perception.tracking`) - persistent ids for cubes and baskets, id-based masking.
2. **Antiglare** (`perception.antiglare`) - fuse two cameras to suppress glare (baseline only).

Frames come from `perception.sources`: images, videos, webcams and the RealSense D415.

## Run

```bash
# from this folder; use your env that has numpy + opencv-python
PYTHONPATH=src:tests python -m unittest discover -s tests          # 48 tests, no camera needed
PYTHONPATH=src python scripts/track_demo.py tests/fixtures/scene.webp --keep cube:3 basket:1 --out out/
# for a real install:  uv pip install -e .   (extras: .[realsense], .[openvino])
```

## RealSense

`sources/realsense.py` (`RealSenseSource`) is the library version of the verified scripts
`scripts/camera_preview.py` (live colour + depth window) and `scripts/camera_selftest.py` (headless
check, saves snapshots). Setup that was verified: D415 fw 5.15.1.55 on USB 3, Python 3.13,
`pyrealsense2-macosx` 2.56.5 (unofficial wheel; no official macOS arm64 wheel exists).

```bash
# from the Physical_AI folder; macOS needs root, and `env` keeps PYTHONPATH through sudo
sudo .venv/bin/python perception/scripts/camera_selftest.py --out /tmp/rs
sudo env PYTHONPATH=perception/src .venv/bin/python perception/scripts/track_demo.py realsense --hackathon --show
```

**Live preview.** The second command opens a window with the tracker overlay (left) and the id-masked
view (right) on the live D415 feed. The tracker runs on a worker thread that always takes the newest
frame, so the camera view stays at full rate; the HUD shows display fps and tracker ms/Hz (measured
~90 ms per update, ~11 Hz, at 1280x720 on the M1 Pro, colour only). Keys: `c` = calibrate on the
current frame (arm parked, no hands in view; also fits the table plane from depth), `q` = quit.
Options: `--keep cube:4 basket:1` (ids kept in colour), `--mode black`, `--roi roi.json`,
`--width/--height/--fps`, `realsense:<serial>`. To record a tracked video from a recording instead:
`scripts/render_tracking_video.py` (overlay | masked | per-track state timeline).

Frames are BGR uint8 plus depth in float32 **metres**, aligned to colour. The macOS workarounds
(root check, one shared `rs.context()`, hardware reset before start, 15 s first-frame timeout,
`os._exit` at the end) are documented in the module. Scripts using it must finish with
`exit_cleanly(code)`. Use a USB 3 cable: a USB 2 one caused the first failures. For two cameras
(antiglare) create one `RealSenseSource(serial=...)` per camera in the same process.
`tests/test_realsense_source.py` checks our logic against a fake driver; the real hardware path has
only been exercised through the original scripts, not through `RealSenseSource` yet.

## Live app (`scripts/live_app.py`)

The easy way to use everything: one window with a toolbar, the camera view and a status bar.

```bash
sudo env PYTHONPATH=<repo>/perception/src <venv>/bin/python <repo>/perception/scripts/live_app.py
```

| Control | What it does |
| --- | --- |
| cube numbers | every cube gets a big number badge (its id, 1-9), coloured by state: green visible, orange hidden, red moved away, magenta held, cyan in a basket. Baskets are tagged `B1`, `B2`... Badges are placed so they do not overlap |
| click a cube / its badge, or press `1`-`9` | select it (yellow ring). The Masked view then shows only the selected objects in colour, the rest grey or black |
| `Record` `[R]` | saves `rec_<time>_raw.mp4` (camera), `_tracked.mp4` (overlay) and `_masked.mp4` (selection) to `recordings/`, at a constant frame rate so they play at real speed |
| `Draw ROI` `[O]` | click the corners of the table area on the live view; `Enter` or right-click finishes, `Backspace` undoes, `Esc` cancels. Applied immediately, saved to `roi.json`, loaded on the next start. `Clear ROI` removes it |
| `Calibrate` `[C]` | learn permanent clutter and (with depth) the table plane. Clear the table of hands first |
| `View` `[V]` | Tracking / Masked / Split |
| `Mask` `[M]` | grey or black background in the masked view |
| `Select none` `[X]`, `Quit` `[Q]` | |

Cube numbers are track ids: a cube that is hidden for less than 5 s keeps its number, one hidden
longer is forgotten and its number goes to the next new cube (so numbers stay 1-9). `live_app.py` also
takes a video file or camera index instead of the RealSense, `--no-hackathon` (generic colour
settings), `--out-dir`, `--roi PATH`, `--max-width`.

The window is OpenCV only (no GUI toolkit). `perception/app/live_app.py` keeps all behaviour in
`on_mouse` / `on_key` / `compose`, which `tests/test_app.py` drives without a window.

## Tracking

```python
from perception.tracking import ColorBlobConfig, ColorBlobDetector, SceneTracker, load_roi, render

cfg = ColorBlobConfig.hackathon()            # preset for the scene: red/blue/green bricks, 3 bowls
cfg.roi = load_roi("roi.json")               # optional workspace polygon (scripts/pick_roi.py)
tracker = SceneTracker(ColorBlobDetector(cfg))
tracker.calibrate(frame.color, frame.depth)  # once: arm parked, no hands in view
tracks = tracker.update(frame.color, depth=frame.depth)      # list[Track], all states
view = render(frame.color, tracks, keep=["cube:3", "basket:1"], mode="grey")   # or "black"
```

`calibrate()` learns what is permanent: the table plane (with depth) and always-dark / always-tall
clutter, so it never counts as something hiding a brick. Skipping it still works, with those
false-occlusion risks. Same thing from the command line:
`track_demo.py <source> --hackathon --calibrate [--roi roi.json]`.

`keep` is a mixed list of cube and basket ids; `keep=None` keeps everything. A kept id that is
currently hidden shows nothing.

**Identity rules** (colour is identity - the cubes have different colours):

| Situation | State | What happens |
| --- | --- | --- |
| Cube not detected, its spot is covered (arm, other object, or closer depth) | `OCCLUDED` | id + position kept. Only a detection near that spot can be it, so a same-colour cube appearing elsewhere gets a **new id** |
| Not detected, spot visible and empty for `vanish_frames` | `MOVED_UNSEEN` | any new same-colour detection **reuses the id** |
| Vanishes while the gripper is near (needs `gripper_xy`) | `HELD` | follows the gripper; reusable by colour |
| Vanishes / is released over a basket | `IN_BASKET` | `container` = basket id; reusable by colour |
| Unmatched detection | tentative | needs `confirm_frames` hits (misses decay hits) before an id is issued, so noise never burns ids |

**Forgetting.** A track that has not been detected for more than `forget_after_s` (5 s, real time,
whatever its state: hidden, moved away, held or in a basket) is deleted and its number is freed;
the next new object takes the lowest free number, so cube numbers stay 1-9. After that, a same-colour
brick that shows up is a new object, not the old one coming back. Replays pass video time with
`tracker.update(..., t=seconds)` (the scripts do), live runs use the camera timestamps.
Set `TrackerConfig(forget_after_s=None)` to keep hidden tracks forever.
Baskets use the same machinery with a larger gate.

**Duplicate bricks (e.g. 2 red + 2 blue).** Colour cannot say *which* red it is, so:
- while bricks sit still or are tracked, identity is position (nearest within the gate), not colour;
- when a lost brick is re-acquired by colour, all lost same-colour candidates (within
  `colour_tie_tolerance` hue units of the best match) are equal, and the **nearest to where it was
  last seen wins**, then the most recently lost;
- if more than one candidate existed, `track.ambiguous_with` lists the others (shown as `?2` in the
  debug overlay) for `ambiguity_ttl` frames. It is a guess: fix it with `tracker.swap_ids("cube:1", "cube:2")`;
- it can still swap two same-colour bricks that were both hidden/moved and rearranged unseen.
  Feeding `gripper_xy` from the arm makes carried bricks follow the gripper and removes most cases.

**Detector.** `ColorBlobDetector` is the baseline: saturated colour on a low-saturation table.
Blobs are split into one-colour pieces (touching bricks of different colours), then classed as basket
(big, convex) or cube (compact, not a sliver). What it filters, all measured on the first D415 footage
(`NOTES-footage-2026-12-05.md`):

| Problem | Filter |
| --- | --- |
| pale lavender bowl (S~70) vs table (S 5-30) | saturation gate depends on hue: warm hues S>=150, cool hues S>=50 |
| skin, wood, cables (warm, S~130) | the warm gate above; skin-toned pixels are also reported as occluders |
| yellow bottle, other wrong-colour clutter | `cube_hues` whitelist (set by `ColorBlobConfig.hackathon()`) |
| arm base, far edge, clutter outside the workspace | `roi` polygon |
| specular rim slivers | min width, aspect, fill, cube saturation |
| red brick touching the orange bowl (7 hue units apart) | finer hue split inside baskets (strict seed, looser grow); the bowl mask is rebuilt without the brick |
| blue brick in the cyan bowl (identical hue) | depth only: a bump over the bowl floor (`bump_height`) |
| hands, arms, tall objects | with depth: height above the table plane (`cube_max_height`) |

**Depth** (when `calibrate()` was given a depth frame): the table plane is fitted by RANSAC in
disparity space (`tracking/table.py`, no intrinsics needed), so every detection gets a height in
metres. Occluders become "closer to the camera than the table by `occluder_height`" - this sees a
white arm over a white table, which colour cannot. Depth == 0 is never trusted (NaN height).
Without depth, occluders are dark pixels plus skin tones, minus what `calibrate()` saw as permanent.

**Hands carrying bricks.** A brick lifted to the camera looks several times bigger. A detection over
`max_area_ratio` (2.5x) the brick's median apparent size cannot take over that brick's track or spawn
a new one, and keeps being ignored as it travels (`_blob_trail`). The track stays `OCCLUDED` at its
last spot until the spot is seen empty, then the brick is re-found by colour wherever it lands.
Match gates scale with the object's apparent size (perspective), not with the image width.
A new same-colour detection waits while a same-colour track is in limbo (uncovered but not yet
declared gone), so a brick moved while hidden is not split into two ids.

## Status vs the footage notes

| Notes item | Status |
| --- | --- |
| 1 lavender bowl missed | fixed, checked on the clip |
| 2 skin / arm false tracks | fixed on the clip (saturation gate, hue whitelist, size rule); with depth also by height |
| 3 static colourful clutter (yellow bottle) | fixed by `cube_hues` / `roi`; depth height as a second guard |
| 4 blue brick vs cyan bowl | red-vs-orange fixed on the clip; blue-in-cyan **needs depth** (synthetic test only) |
| 5 rim slivers | fixed on the clip |
| 6 two red bricks | clip now keeps both ids correct through a hand carry; nearest-position rule + `ambiguous_with` + `swap_ids` |
| 7 dark pixels as occluder | replaced by depth height / skin tones, with `calibrate()` for permanent clutter; synthetic tests |

The clip is a screen recording, so the depth paths (table plane, heights, bumps, depth occluders)
are tested on synthetic depth only and still need a raw `RealSenseSource` run.

## Known limits / TODO

- **RealSenseSource** and everything depth-based are untested on the real camera (needs a `sudo` run).
- Without depth, a white arm over a white table cannot be seen; bricks under it look "gone" after
  `vanish_frames`. Use depth, or feed an arm `occluders` mask (and `gripper_xy`) from the SO-101 joint
  states. `gripper_xy` also makes carried bricks `HELD` and follow the gripper.
- The hue whitelist and saturation gates were tuned on one recording (one lighting). Hue shifts with
  lighting (red read 179, 0 and 175 in different places); re-check `ColorBlobConfig.hackathon()` at
  the venue, and re-run `scripts/pick_roi.py` after moving the camera.
- A new brick appearing next to an existing brick while a hand is over it can be mistaken for the hand.
- Touching bricks of the same colour merge into one blob (no hue cue to split them).
- Positions are in pixels. A table-plane homography (ArUco / table corners) would make everything
  camera-angle independent; the gates only compensate by object size.
- Matching is greedy lowest-cost-first, fine for a handful of objects.
- **Antiglare** is a baseline (clip + low saturation -> per-pixel weighted blend) and assumes B is
  already registered onto A. Calibrating the D415 <-> webcam homography and validating on real
  glare is the open work. The white table is close to clipping, so the thresholds need care.
- Not built: virtual camera so Physical AI Studio can record the masked feed; OpenVINO export;
  latency/power benchmarks.
