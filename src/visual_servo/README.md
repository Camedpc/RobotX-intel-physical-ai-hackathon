# Visual servoing: centre on a brick, descend, scan (sim + real arm)

Approach a brick with the wrist camera only:

```text
INIT     start view: camera looking straight down, brick off-centre (like the real overhead photo)
CENTER   detect the brick (edges + corners) -> PID on the pixel error -> move in the table plane
DESCEND  keep centring while lowering the TCP to 10 cm above the table (z = 0 of the robot base)
SCAN     hold position, turn the wrist roll 180 deg, save a frame every 15 deg
```

The camera's optical axis is kept vertical during CENTER and DESCEND.

![sim](docs/servo_sim.jpg)

*Top: start view (CENTER) with the detection and error vector, and the external view. Middle: end of
DESCEND, brick centred, TCP at 10.0 cm. Bottom: three scan frames and the same detector on the real
wrist camera.*

## Run it

Uses the sim's venv (`cd src/sim && uv sync` once), from the repo root:

```bash
MUJOCO_GL=egl uv run --project src/sim python src/visual_servo/sim_servo.py --video
```

```bash
MUJOCO_GL=egl uv run --project src/sim python src/visual_servo/sim_servo.py --runs 20
```

Output goes to `src/visual_servo/sim_out/` (git-ignored): `servo_seed0.mp4` (wrist view with overlays |
external view), `log_seed*.csv` (pixel error, TCP, camera tilt, roll, brick yaw per step),
`plot_seed0.png`, `frame_*.jpg` and `scan/`.

Useful options: `--goal-height 0.10`, `--height-ref tcp|camera`, `--kp/--ki/--kd`, `--max-speed`,
`--descend-speed`, `--center-tol`, `--scan-deg/--scan-step/--scan-speed`, `--brick-pos`, `--start-offset`,
`--target-px` (centre the brick on another pixel than the image centre).

## Result (2026-12-05, 20 random seeds)

20/20 episodes centred, descended and scanned. Brick position, brick yaw/face-up and start pose are
randomised for each seed.

| | |
|---|---|
| Time (sim) | 7.8–13.5 s, of which the scan is ~5 s |
| Final centring error | 4.6–7.9 px (< 8 px tolerance, about 3–4 mm at that height) |
| Final height | TCP at 10.0 cm (2 runs 10.3 cm) |
| Camera tilt while approaching | 0.05° (2.5° in the 2 runs whose start pose was at the edge of reach) |

![plot](docs/plot.png)

## How it works

- **Detector** ([`detector.py`](detector.py)): per-channel Canny edges cut the coloured mask into separate
  regions, so a brick touching a plate is still its own object. Regions are kept if coloured (the table is
  grey, the jaws white), brick-sized, compact and not touching the image border. Footprint = `minAreaRect`
  (centre, size, yaw). Corners = polygon fit of the hull plus Shi-Tomasi corners. Outlier gate
  (60 px jump) and a low-pass filter on the centre. Works unchanged on the real wrist image.
- **Control** ([`sim_servo.py`](sim_servo.py)): pixel error → metres in the image plane
  (error × depth / focal length) → rotated into the robot base frame with the camera's orientation → PID
  (anti-windup) → new TCP target. Max 6 cm/s in the plane, 3 cm/s down; it only descends while roughly centred.
- **IK**: damped least squares on all 5 arm joints. Targets: TCP position plus camera optical axis = straight
  down. Multi-start for the first pose, then tracking from the current joints. If the target is out of reach,
  the target is reset to what the IK reached, so the PID can't wind up against a limit.

## Things learned (matter on the real arm)

- **Keep the camera vertical, not the gripper.** The wrist camera sits ~33° off the gripper axis. A perfectly
  vertical gripper is only reachable with the TCP below ~10 cm, in a 3 cm-wide strip (`wrist_flex` is
  limited to ±95°). With the camera vertical (gripper tilted 33°, wrist roll ~93°) the TCP can go up to ~17 cm
  high from x ≈ 0.17 m outward. The camera is then 7.4 cm above the TCP.
- **The area right under the gripper is hidden by the jaws.** The brick has to start ahead of the gripper in
  the image (upper half). With a vertical camera nothing closer than x ≈ 0.15–0.17 m from the base can be
  approached, so the inspection spot at x = 0.16 m (`layout.yaml`) is at the edge. The sim moves the brick
  to (0.23, 0.07) ± 1.5 cm, clear of the plates. Consider moving the real inspection spot outward.
- **Scanning tilts the camera.** Rolling the wrist swings the off-axis camera around the brick (up to ~40° tilt,
  brick up to ~80 px off-centre), so the scan sees the brick from different sides. That's intended: no
  re-centring during the scan.
- The sim's wrist camera has a 75° vertical FOV. Our real one is ~47° at 1280x720
  ([`camera_calib`](../camera_calib/README.md)), so gains in px are not 1:1. The controller converts pixels to
  metres with the focal length, which keeps the PID gains in metres.

## On the real arm: `real_servo.py`

The same loop on the SO-101 ([`real_servo.py`](real_servo.py), kinematics in [`so101_kin.py`](so101_kin.py)).
Stop Studio from using the follower first.

```bash
# 1. dry run: window with detection and what the controller would do; the motors never move
uv run src/visual_servo/real_servo.py --port /dev/ttyACM0 --dry-run
```

```bash
# 2. real run: moves to the start pose (start_pose.json), probes, centres, descends to TCP 10 cm, scans
uv run src/visual_servo/real_servo.py --port /dev/ttyACM0 --video
```

**Start pose**: [`start_pose.json`](start_pose.json) (raw ticks, saved 2026-12-05 from the arm in a view where the
camera looks straight down: TCP at (21.1, −1.7, 16.0) cm). Use `--start-pose <file>` for another one, or
`--teach` to place the start view by hand (torque off, hold the arm, ENTER). In the window:
**SPACE** pause, **S/ESC** stop and hold, **R/Q** return to the rest pose and release. Output (CSV log,
`servo.mp4`, scan frames, `result_0.json`) goes to `src/visual_servo/real_out/<time>/` (git-ignored).

How it differs from the sim script:

- **Kinematics from the URDF + our calibration** (`setup/calibration/erh_follower.json`, lerobot's
  degree convention), in numpy. `gripper_link` matches the sim's `gripper` body exactly, and the TCP
  is the sim's `gripperframe` site, so "TCP 10 cm" means the same on the arm. Joint limits = the
  calibrated range (the real `wrist_flex` goes past the URDF's 95°; the start pose uses ~102°).
  `--sim` also applies the URDF limits, since the sim's joints stop there.
- **Camera mount**: `camera_calib/wrist/handeye/handeye.json` if it exists, otherwise the sim's mount
  (with a warning). Our saved overhead pose comes out ~23° from vertical even with the best roll offset,
  and a roll offset of ~170–180° fits best: the real mount probably differs from the sim's. Run the
  hand-eye calibration.
- **PROBE phase: the image Jacobian is measured, not assumed.** Before centring, the arm visits ±1.5 cm in
  x and y and fits how the brick moves in the image (least squares, measured TCP positions, undistorted
  coordinates). Control uses this, so a wrong camera mount can't drive the arm the wrong way. The model's
  prediction is printed next to it as a **mount check** (degrees apart): ~1–5° means the mount is right.
- **Orientation: the camera stays as vertical as it is in the start view.** Without a hand-eye result,
  `--start-is-vertical` (default on the real arm) takes the start view as the definition of "straight down":
  the model's camera mount is rotated so its optical axis points down at the start joints
  ("model mount corrected by 54 deg" with our pose; the sim's mount is off by that much). The IK then holds
  that axis vertical everywhere during CENTER and DESCEND, not just the start orientation. The camera's
  rotation about its own axis stays unknown, so the mount check still reads ~90° until hand-eye; that is
  expected, and control uses the measured Jacobian. With a hand-eye result the camera is made exactly
  vertical (ALIGN). `--no-start-is-vertical` keeps the old behaviour (hold the start axis as it is).
- **Lens distortion**: control works in undistorted normalised coordinates (k1 = −0.42 on our lens).
- **Gentler defaults**: 3 cm/s in the plane, 2 cm/s down, joints ≤ 40°/s, scan 30°/s.
- **Safety**: TCP never commanded below `--goal-height`/`--min-z` (8 cm), workspace box
  (x 0.12–0.38, |y| ≤ 0.25, z ≤ 0.30 m), stop on IK failure, following error > 15° (blocked or overloaded),
  TCP below the floor, or brick lost for 1.5 s. After a stop the arm **holds** (torque on); after success or
  R/Q it returns to where it was before the run and releases.

### Tested against the sim (same code, `--sim` backend)

`--sim` swaps the arm for MuJoCo: ticks ↔ radians go through the same calibration file, and the controller
uses `so101_kin.py`, not MuJoCo's kinematics. `--sim-mount-error` rotates the controller's camera mount
about the gripper axis to imitate a wrong or missing hand-eye calibration.

```bash
MUJOCO_GL=egl uv run --project src/sim python src/visual_servo/real_servo.py --sim --runs 6 --sim-mount-error 30
```

| Camera mount in the controller | Result | Mount check |
|---|---|---|
| correct | 6/6 | 1–5° |
| wrong by 30° | 6/6 | 27–31° |
| wrong by 180° | 6/6 | 155–159° |

Each run takes ~20 s (probe ~3 s, scan ~6 s); final error < 10 px, TCP 10.0–10.3 cm. "nan" in the mount
check means the model check reached the arm's reach limit and was skipped.

With `--start-is-vertical` and the mount wrong by 30° or 180°: 4/4 each, camera tilt 0.1° while
approaching, TCP 10.0–10.3 cm, 11 scan frames.

**Reach from our start pose** (calibrated limits, corrected mount): from TCP 16 cm down to 10 cm the TCP can
move ±3 cm in x and y with the camera vertical, except −x (towards the base) at 16 cm, which is 5 mm short.

### Real-arm runs

**Run 1 (2026-12-05)**: start pose, probe and centring worked (150 px → 3 px; measured Jacobian 144° from
the model, as expected without hand-eye). It stopped with "brick lost in DESCEND":

- **Gravity sag**: the STS3215s are position-only, so under load the arm sat 1–1.5 cm below the command
  (TCP 8.4–8.9 cm for a 10 cm target, camera tilt 4–5.5°). "Reached 10 cm" was never true, so it hovered.
  Fix: per-joint integral sag compensation (`--sag-comp 1.5` 1/s, max `--sag-max-deg 8`, 0 = off); the
  sent position is offset until the *measured* joints match the IK. DESCEND also ends once the measured
  TCP is below goal + `--z-tol` (5 mm).
- **Brick moved ~180 px in the image** after 45 s, and the 80 px jump gate rejected it from then on.
  Fix: after `--reacquire-after` 0.4 s without a detection the gate is dropped and the best detection is taken.

The brick in that run lay upside down (hollow side up); the outline is jagged but it was tracked.

### First time on the arm

1. `--dry-run`: check the brick is detected (green outline) and the target arrow is sane. Torque is on but
   the arm doesn't move.
2. Real run with a hand near the arm and a finger on S/ESC. Watch the PROBE moves (1.5 cm each) and read
   the mount check in the terminal.
3. If centring oscillates: lower `--kp` (1.0) or `--max-speed`. If it's slow: raise them. Steady offset:
   raise `--ki` a little.
4. Run `camera_calib/so101_handeye.py` (needs the board's measured square size). After that the camera is
   made exactly vertical and the mount check should read a few degrees.

## Continue on another computer

Everything needed is in this branch (`wrist-camera-visual-servo`):

| What | File | Specific to |
|---|---|---|
| Arm calibration (ticks ↔ degrees, ranges) | `setup/calibration/erh_follower.json` | **this** follower arm |
| Kinematics (URDF) | `src/camera_calib/so101_new_calib.urdf` | SO-101 |
| Wrist camera intrinsics (1280x720, RMS 0.66 px) | `src/camera_calib/wrist/camera_intrinsics.yaml` / `.json` | **this** camera + lens |
| ChArUco photos behind the intrinsics (32) | `src/camera_calib/wrist/images/` | re-run `so101_charuco_calibration.py calibrate` |
| Start pose (camera straight down) | `src/visual_servo/start_pose.json` | this arm + mount |
| Camera mount (hand-eye) | `src/camera_calib/wrist/handeye/handeye.json` | **not done yet**: sim default + `--start-is-vertical` |
| Real-arm runs (logs + videos) | [`recordings/`](recordings/README.md) | for offline analysis |

Setup (Linux or macOS, needs [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/Camedpc/RobotX-intel-physical-ai-hackathon.git
cd RobotX-intel-physical-ai-hackathon && git switch wrist-camera-visual-servo
(cd src/sim && uv sync)
```

Without the arm, work against the sim (same controller code as on the arm). `MUJOCO_GL=egl` is for
headless Linux; on macOS leave it out.

```bash
MUJOCO_GL=egl uv run --project src/sim python src/visual_servo/real_servo.py --sim --runs 4 --sim-mount-error 180 --start-is-vertical
```

```bash
MUJOCO_GL=egl uv run --project src/sim python src/visual_servo/sim_servo.py --runs 20
```

With the arm plugged into the other computer: same commands as above (`uv run src/visual_servo/real_servo.py
--port <port> --video`). The serial port can differ (`/dev/ttyACM*` on Linux, `/dev/tty.usbmodem*` on
macOS); on Linux the wrist camera is found by its USB id (`--camera wrist`), on macOS pass its index (`--camera 1`). Stop Studio from
using the follower first.

### What to improve next

1. **Test the sag compensation on the arm** (TCP should read 10.0 cm at the end, camera tilt < 1°). The
   sim has no gravity sag, so it doesn't exercise it. If it hunts, lower `--sag-comp`.
2. **Sag at the start pose**: the move to the start pose sends raw ticks without compensation (run 2
   started at 15.1 cm instead of 16.0).
3. **Hand-eye calibration** (`camera_calib/so101_handeye.py`, needs the board's measured square size):
   gives the real camera mount, exact vertical, and a meaningful mount check.
4. **Detector on an upside-down brick**: the outline is jagged (hollow side up); a convex-hull or
   `minAreaRect` of the coloured blob would give a steadier centre.
5. **Add gravity sag to the `--sim` backend** (e.g. an offset proportional to the gravity torque) so
   the compensation can be tuned without the arm.
