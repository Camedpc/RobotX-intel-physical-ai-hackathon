# Camera calibration (wrist camera)

Two steps: **intrinsics** (lens: focal length, distortion) and **hand-eye** (where the camera sits on the
gripper). Both use the printed ChArUco board.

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

## Hand-eye calibration (camera on the gripper)

[`so101_handeye.py`](so101_handeye.py) finds `T_gripper_camera`: the wrist camera's pose in the
`gripper_link` frame of the SO-101 URDF ([`so101_new_calib.urdf`](so101_new_calib.urdf), copied from
Studio's so101 plugin). It also gives the board's pose in the robot base frame, i.e. where the table is.

How it works: the board stays taped flat on the table. For each arm pose the script saves a photo and the
joint ticks. Forward kinematics (URDF + `setup/calibration/erh_follower.json`, lerobot's degree convention)
gives the gripper pose; solvePnP with the intrinsics above gives the board pose in the camera;
`cv2.calibrateHandEye` solves for the camera mount. All five OpenCV methods are run, and the one whose
board pose agrees best across samples is kept.

**The board's real size matters here.** Measure a square and a marker on the print (in meters).

```bash
# 1. tape the board flat on the table; stop Studio from using the follower
uv run src/camera_calib/so101_handeye.py capture --port /dev/ttyACM0 --square-length 0.0XX --marker-length 0.0XX
#    F = free the arm (hold it!) and move it; SPACE = lock, settle, save; Q = quit (arm returns, torque off)

# 2. solve
uv run src/camera_calib/so101_handeye.py solve --square-length 0.0XX --marker-length 0.0XX
```

Output: `wrist/handeye/handeye.json` (`T_gripper_camera` and `T_base_board` as 4x4 matrix, xyz, rpy,
quaternion), plus `samples.jsonl` (joint ticks per photo, in git) and `images/` (not in git).

Tips for a good result:

- 15–25 samples. Vary the **wrist roll** and the **tilt** (wrist flex, shoulder pan) between samples:
  hand-eye needs rotations about different axes. Pure sliding moves add nothing. The solver warns if
  the largest rotation between two samples is under 30°.
- Keep the board 15–40 cm from the camera, fully flat, and don't touch it during the run.
- Check the live "board distance" against a tape measure; if it's off, the square length is wrong.
- Quality: the board's position in the base frame should agree to within a few mm across samples
  ("RMS mm" in the output). The SO-101's own accuracy (manual calibration, backlash, sag) limits this,
  so 3–10 mm is realistic. Remove the worst samples it lists, or recapture, if it's much higher.
- Tested on synthetic data (recovers a known mount to 0.5 mm / 0.1°). The real-arm accuracy depends on
  how well the URDF zero matches our `erh_follower` calibration.
