# RobotX — project context

Team RobotX, Intel Physical AI Challenge (ERH 2026). An SO-101 arm inspects Duplo bricks, detects
defective ones with Anomalib and sorts them onto plates, all on an Intel Core Ultra laptop.
Judging: task success, Intel tech (NPU/iGPU, OpenVINO), efficiency (measured latency/power/thermals),
creativity — 25 points each. Challenge docs: `docs/`.

## Hardware

- Intel Core Ultra X9 388H laptop (Ubuntu 26.04; GPU/NPU user-space drivers are NOT preinstalled: `setup/setup_host.sh`) commands the
  robot and trains Anomalib on its iGPU (XPU). VLA/ACT policies train on Modal (NVIDIA, $100 credit each).
- SO-101 leader + follower, wrist camera, RealSense D415 on a tall tripod (`overhead`, has depth),
  a second depth camera on a mini tripod across the table (`side`), three plates (blue, orange, purple).

## Pipeline (decided)

```
loop:
  ROTATE   ACT policy tips the brick on the table          (imitation learning, small + fast)
  INSPECT  crop the brick, Anomalib score per view          (OpenVINO on NPU / iGPU)
  repeat ROTATE/INSPECT a fixed number of times; final orientation is not predictable
  DECIDE   threshold per camera; flag on 2 high views or 1 very high (limits false alarms)
  PLACE    SmolVLA: "put the defective brick on the left red plate" (language-conditioned)
```

Why: rotation is one fixed skill, so ACT (fast, cheap to retrain) fits; the VLA is used only where the
instruction changes. The orchestrator is hard-coded: the decision is a threshold, which is auditable.
Fallback if SmolVLA ignores the instruction: two ACT place policies chosen by the orchestrator.
Every step needs a timeout and a safe stop.

## Code

- `src/anomaly/` — Anomalib 2.7.0 (version from the readiness deck). `capture.py` (real images),
  `train.py` (PatchCore/PaDiM/EfficientAd, auto-uses Intel XPU, exports static 1x3x256x256 OpenVINO
  FP32 + INT8), `infer.py` (camera or folder, per-defect summary, `--bench`, `--device CPU|GPU|NPU`).
  Install with `uv sync --extra xpu` (laptop) / `cu130` (NVIDIA) / `cpu`.
- `src/sim/` — MuJoCo copy of the table for Physical AI Studio (`physicalai-mujoco-plugin~=0.6.1`):
  `layout.yaml` → `make_scene.py` → scene; `lego_scene.py` registers it in the plugin (via a `.pth`),
  randomizes bricks (random face up) on reset, adds `overhead`, `side`, `*_depth` cameras.
  `run_sim.py` starts it or `--install-studio <backend venv>` adds it to Studio's scene list.
  `anomaly_data.py` renders synthetic brick images (5 sizes, 6 colours, 5 defect types) for Anomalib.

## Gotchas (learned the hard way)

- Station/arm setup and its pitfalls: `docs/station-setup.md`. Arms are calibrated as `erh_follower` /
  `erh_leader` (lerobot 0.7 from Studio's backend venv); reuse those ids in Studio. Both arms have 7.4 V
  motors (8 V limit) and run on 5 V supplies; never 12 V. Studio's follower voltage MISMATCH warning is a false alarm.
- Studio project "Robot'X hackathon": robots erh_follower (/dev/ttyACM0) + erh_leader (/dev/ttyACM1),
  cameras overhead (D415 310423023489), side (D415 344223023468), wrist (Innomaker SN0001), all 640x480@30,
  environment `sorting_station`. Follower wrist_roll zero was shifted +1024; leader still needs the same shift.

- Anomalib export with default dynamic shapes bakes in batch 2: always export static
  (`input_size` + `onnx_kwargs={"dynamic_axes": {}}`); INT8 calibration needs a batch-1 datamodule.
- PatchCore holds all training patch features on the GPU (~6 MB/image, doubled while stacking):
  ~350 images max on 8 GB. Use a `good_test/` folder for good test images.
- Depth is fed to policies as a colourised image with a **fixed** range (`src/sim/depth_color.py`);
  the real-camera bridge (not written yet) must use the same function and `near`/`far`.
- Studio's own RealSense driver can enable depth but never records it; depth needs a
  v4l2loopback bridge (planned) exposing colour + depth as USB cameras.
- The sim plugin keeps scenes in private tables; `lego_scene.py` patches them and is pinned to 0.6.x.
- Policies trained only in sim won't transfer; mix sim + real episodes. Rotation transfers worst.

## Status (2026-12-05)

- Done: station setup (drivers script, both arms set up + calibrated, teleop 30 Hz), Anomalib pipeline, synthetic data generator, sim scene with 5 camera streams.
- Not yet: real image capture, threshold tuning, real-camera depth bridge, orchestrator,
  ACT/SmolVLA training, NPU/iGPU benchmarks on the laptop, wrist camera pose matched to the real one,
  `layout.yaml` measured on the real table.
- Open question for organizers: is a VLA required, and what is the "Robotics AI Suite" in the rubric?
