# Camera calibration (wrist camera)

Intrinsic calibration of the SO-101 wrist camera (Innomaker U20CAM, `/dev/v4l/by-id/*Innomaker*-video-index0`)
with a ChArUco board. The arm is locked in an overhead pose so the camera looks down at the table while
the board is moved around underneath it.

## Result (2026-12-05)

| | |
|---|---|
| Resolution | 1280x720 |
| RMS reprojection error | 0.66 px (19 of 32 photos usable) |
| fx, fy | 829.6, 829.4 px |
| cx, cy | 699.9, 358.0 px |
| Distortion (k1 k2 p1 p2 k3) | -0.424 0.216 -0.0002 -0.0010 -0.068 (strong barrel, wide-angle lens) |

Files in [`wrist/`](wrist/):

- `camera_intrinsics.yaml`: OpenCV `FileStorage` (`camera_matrix`, `distortion_coefficients`)
- `camera_intrinsics.json`: same values plus per-view errors and the board spec
- `so101_overhead_pose.json`: the overhead arm pose, in raw servo ticks
- `images/`: the 32 raw photos. **Not in git** (~40 MB); they stay on the laptop.

Load it:

```python
import cv2
fs = cv2.FileStorage("src/camera_calib/wrist/camera_intrinsics.yaml", cv2.FILE_STORAGE_READ)
K, D = fs.getNode("camera_matrix").mat(), fs.getNode("distortion_coefficients").mat()
undistorted = cv2.undistort(frame, K, D)
```

## Board

Printed ChArUco board: **10x7 squares, `DICT_6X6_50`** (marker ids 0–34), new (non-legacy) pattern.
These are the script's defaults. The square size was not measured: `0.030` / `0.022` m are placeholders.
That does not affect the intrinsics above, only anything metric (board pose, table plane). Measure a
square and pass `--square-length` / `--marker-length` before using it for that.

## Redo it

Stop Studio from using the follower arm first (the script needs the serial port). The script installs its
own GUI build of OpenCV through `uv`, because Studio's backend venv only has headless OpenCV.

```bash
# take photos: arm moves to the saved pose (or --teach to set a new one by hand, then press L)
uv run src/camera_calib/so101_charuco_calibration.py capture --port /dev/ttyACM0
# SPACE saves a photo, Q quits (arm returns to its start pose, torque off)

# calibrate from the photos
uv run src/camera_calib/so101_charuco_calibration.py calibrate --images src/camera_calib/wrist/images
```

Other options: `--camera` (default `wrist`, or an index / `/dev/videoN`), `--width/--height`, `--no-arm`,
`--keep-torque`, and `board` to print a new board.

## Gotchas

- **Resolution matters.** This calibration is for 1280x720. Studio records the wrist camera at
  640x480, which is a different aspect ratio (likely a crop), so these numbers don't simply scale down.
  Recalibrate with `capture --width 640 --height 480` if you need intrinsics for the recorded frames.
- The markers are small and a little soft at this distance. OpenCV's default ArUco settings found almost
  none, so the script uses tuned detector settings (`make_detector`). For better photos, hold the board
  closer and cover the image corners and edges. Fewer than 12 corners means a photo is skipped.
- The pose is in raw ticks after the motors' homing offsets. If the arm is recalibrated or a joint zero
  is shifted (`setup/shift_joint.py`), re-teach it with `--teach`.
- Camera 0 is the laptop webcam, not the wrist camera; `--camera wrist` finds the Innomaker by USB id.
