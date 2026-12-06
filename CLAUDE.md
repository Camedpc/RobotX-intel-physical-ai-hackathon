# RobotX — project context

Team RobotX, Intel Physical AI Challenge (ERH 2026). An SO-101 arm inspects Duplo bricks, detects
defective ones with Anomalib and sorts them onto plates, all on an Intel Core Ultra laptop.
Judging: task success, Intel tech (NPU/iGPU, OpenVINO), efficiency (measured latency/power/thermals),
creativity — 25 points each. Challenge docs: `docs/`.

## Hardware

- Intel Core Ultra X9 388H laptop (Ubuntu 26.04; GPU/NPU user-space drivers are NOT preinstalled: `setup/setup_host.sh`) commands the
  robot and trains Anomalib on its iGPU (XPU). VLA/ACT policies train on Modal (NVIDIA, $100 credit each).
- SO-101 leader + follower, wrist camera, two RealSense D415: tall tripod **in front of** the robot
  (named `overhead` for historical reasons, has depth) and mini tripod at the robot's left beside the
  blue plate (`side`, has depth). Plates: orange = source (bricks to inspect), blue = good, purple =
  defective (roles set in `src/sim/layout.yaml`; change them there if the team decides otherwise).

## Pipeline (decided)

```
until the source plate is empty:
  PICK     ACT: take any brick from the source plate, drop it on the inspection spot
  ROTATE   ACT policy tips the brick on the table          (imitation learning, small + fast)
  INSPECT  crop the brick, Anomalib score per view          (OpenVINO on NPU / iGPU)
  repeat ROTATE/INSPECT a fixed number of times; final orientation is not predictable
  DECIDE   threshold per camera; flag on 2 high views or 1 very high (limits false alarms)
  PLACE    SmolVLA: "put the defective brick on the purple plate" (language-conditioned)
```

Why: PICK and ROTATE are fixed skills with no instruction, so ACT (fast, cheap to retrain) fits; the
VLA is used only where the instruction changes. PICK demos follow one rule (e.g. closest brick to the
robot) so ACT doesn't average between bricks; ending on the inspection spot gives ROTATE a fixed start.
The orchestrator is hard-coded: the decision is a threshold, which is auditable. It also checks
"source plate empty" (colour/depth in the plate area, no learning) and a missed grasp (gripper closed
fully → retry, max 2–3). Fallback if SmolVLA ignores the instruction: two ACT place policies chosen by
the orchestrator. Every step needs a timeout and a safe stop.

## Code

- `src/anomaly/` — Anomalib 2.7.0 (version from the readiness deck). `capture.py` (real images),
  `train.py` (PatchCore/PaDiM/EfficientAd, auto-uses Intel XPU, exports static 1x3x256x256 OpenVINO
  FP32 + INT8), `infer.py` (camera or folder, per-defect summary, `--bench`, `--device CPU|GPU|NPU`).
  Install with `uv sync --extra xpu` (laptop) / `cu130` (NVIDIA) / `cpu`.
- `src/sim/` — MuJoCo copy of the table for Physical AI Studio (`physicalai-mujoco-plugin~=0.6.1`):
  `layout.yaml` → `make_scene.py` → scene; `lego_scene.py` registers two scenes in the plugin (via a
  `.pth`): `lego_table` (PICK: 1–5 bricks on the source plate) and `lego_table_rotate` (one brick on the
  inspection spot), random face up on reset, and adds `overhead`, `side`, `*_depth` cameras.
  `run_sim.py [--task rotate]` starts it or `--install-studio <backend venv>` adds both to Studio's scene list.
  `anomaly_data.py` renders synthetic brick images (5 sizes, 6 colours, 5 defect types) for Anomalib.
- `src/camera_calib/` — wrist camera intrinsics with a ChArUco board (10x7, DICT_6X6_50): locks the
  follower in an overhead pose (raw ticks), saves photos, calibrates. Result in `wrist/` (1280x720,
  RMS 0.66 px); photos are git-ignored. Studio records the wrist cam at 640x480: recalibrate for that.
  `so101_handeye.py`: eye-in-hand calibration (URDF FK + solvePnP + `cv2.calibrateHandEye`) →
  `wrist/handeye/handeye.json` (`T_gripper_link_camera`, board/table pose in base). Needs the measured square size.
- `src/visual_servo/` — wrist-camera visual servoing in the MuJoCo sim: brick detector (edges + corners,
  works on the real wrist image), PID centring with the camera kept vertical (5-joint DLS IK), descend to
  TCP 10 cm, wrist-roll scan. `sim_servo.py --runs 20` → 20/20. `real_servo.py` = real arm (URDF kinematics,
  measured image Jacobian so it works before hand-eye, dry run, safety stops); its `--sim` backend passes
  18/18 incl. a wrong camera mount. Start pose = `src/visual_servo/start_pose.json` (camera straight down);
  `--start-is-vertical` (default on the arm before hand-eye) defines "vertical" from that view. Dry run OK
  on the arm; no moving run yet.

## Gotchas (learned the hard way)

- Station/arm setup and its pitfalls: `docs/station-setup.md`. Arms are calibrated as `erh_follower` /
  `erh_leader` (lerobot 0.7 from Studio's backend venv); reuse those ids in Studio. Both arms have 7.4 V
  motors (8 V limit) and run on 5 V supplies; never 12 V. Studio's follower voltage MISMATCH warning is a false alarm.
- Studio project "Robot'X hackathon": robots erh_follower (/dev/ttyACM0) + erh_leader (/dev/ttyACM1),
  cameras overhead / side / overhead_depth / side_depth (virtual cameras 42/43/40/41 fed by
  `src/depth_bridge`, which must be running) + wrist (Innomaker SN0001), all 640x480@30. Environments: `sorting_station` (all 5 cameras) and `sorting_station_rgb`
  (overhead + side + wrist, no depth: faster training, use for ACT/SmolVLA). Follower wrist_roll zero was shifted +1024; leader still needs the same shift.

- Anomalib export with default dynamic shapes bakes in batch 2: always export static
  (`input_size` + `onnx_kwargs={"dynamic_axes": {}}`); INT8 calibration needs a batch-1 datamodule.
- PatchCore holds all training patch features on the GPU (~6 MB/image, doubled while stacking):
  ~350 images max on 8 GB. Use a `good_test/` folder for good test images.
- Depth is fed to policies as a colourised image with a **fixed** range (`src/sim/depth_color.py`);
  `src/depth_bridge` uses the same function and `near`/`far` from `layout.yaml`.
- Studio's own RealSense driver can enable depth but never records it, so `src/depth_bridge` republishes
  colour + aligned depth as v4l2loopback USB cameras. librealsense locks every node of a D415 while
  streaming, so Studio can't use the D415 colour nodes directly while the bridge runs.
- Never open the Studio environment without the depth bridge running: unfed v4l2loopback devices make
  pynokhwa's camera query hang and eat GBs/s (OOM-killed the whole desktop twice). `setup/studio.sh` caps memory.
- Don't train locally: the iGPU shares RAM and a 5-camera ACT run OOM'd the laptop. Use Modal (A10G).
- The D415 can't measure closer than ~0.3 m: the side camera's lower image is empty until it moves back.
- The sim plugin keeps scenes in private tables; `lego_scene.py` patches them and is pinned to 0.6.x.
- Synthetic-only Anomalib is not usable: PatchCore flags 84-91% of good bricks on varied sets and still
  57% (AUROC 0.74) on 2x2 red studs-up only (`anomaly_data.py --sizes/--colors/--studs-up`). PatchCore beats
  PaDiM everywhere. Train the real detector on real crops from the fixed inspection cameras.
- The wrist camera is ~33° off the gripper axis: keep the *camera* vertical, not the gripper (a vertical
  gripper only reaches TCP z < ~10 cm). Vertical-camera poses need x >= ~0.17 m; the jaws hide what is
  right under the gripper.
- Policies trained only in sim won't transfer; mix sim + real episodes. Rotation transfers worst.

## Status (2026-12-05)

- Done: station setup (drivers script, both arms set up + calibrated, teleop 30 Hz), Anomalib pipeline, synthetic data generator, sim scene with 5 camera streams, real depth bridge (5 cameras in Studio, ~29 fps), ACT trained on 29 rotate episodes (local 5 ep + Modal 15 ep).
- Sim updated for the PICK step (source plate) and the new camera placement (front + side); camera
  poses are estimated from a photo, not measured. Depth near/far kept as recorded (frozen).
- Not yet: real image capture, threshold tuning, orchestrator, ACT for PICK,
  SmolVLA training (needs a 3-camera dataset), NPU/iGPU benchmarks on the laptop, wrist camera pose matched to the real one,
  `layout.yaml` measured on the real table.
- Open question for organizers: is a VLA required, and what is the "Robotics AI Suite" in the rubric?
