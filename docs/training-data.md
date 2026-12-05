# Training data, models and station config

Everything we have recorded and trained so far, where it lives, and how to get it.

> **The dataset and models are not in git.** They are too big (one video is 150 MB, and GitHub rejects
> files over 100 MB), and `.gitignore` excludes `datasets/`, `*.mp4` and `*.ckpt` on purpose. They live
> on the station laptop in Physical AI Studio's storage. This doc tells you how to download them.

Last updated: 2026-12-05.

## At a glance

| What | Where | Size |
| --- | --- | --- |
| Studio project **"Robot'X hackathon"** | Studio on the station laptop | — |
| Dataset **"pick a cube"** (30 episodes) | `~/.local/share/physicalai/datasets/49eee032-9129-48c7-aeac-0d4b491a679b/` | 376 MB |
| ACT model v1 (1-epoch test run) | `~/.local/share/physicalai/models/55042544-5a83-4389-b3cb-bd07e89c6757/` | 1.2 GB |
| ACT model v2 (15 epochs, **use this one**) | `~/.local/share/physicalai/models/c4c3c27f-8c88-4f42-acc0-24468ace3cc6/` | 1.2 GB |
| Arm calibration | [`setup/calibration/`](../setup/calibration/) (in git) | 2 KB |
| Camera bridge (RealSense → Studio) | [`src/depth_bridge/`](../src/depth_bridge/README.md) (in git) | — |

IDs used below:

```text
PROJECT=6dda5632-7534-4fa5-a904-fb2a9b8b947d
DATASET=49eee032-9129-48c7-aeac-0d4b491a679b
MODEL_V1=55042544-5a83-4389-b3cb-bd07e89c6757
MODEL_V2=c4c3c27f-8c88-4f42-acc0-24468ace3cc6
```

## How to get the data

### From the Studio UI (easiest)

On the station laptop, open http://localhost:3000 → project **Robot'X hackathon** → **Datasets** →
**pick a cube** → **Export dataset**. You get a zip that any other Studio can import
(**Datasets → Import dataset**). Models download from the **Models** page.

### From the Studio API

With Studio running on the station laptop (`setup/studio.sh`):

```bash
# Dataset as a zip (LeRobot v3 format)
curl -o pick-a-cube.zip http://localhost:7860/api/dataset/49eee032-9129-48c7-aeac-0d4b491a679b/download

# Model v2 checkpoint
curl -o act-v2.zip http://localhost:7860/api/models/c4c3c27f-8c88-4f42-acc0-24468ace3cc6/download

# Model v2 OpenVINO export (for running on the laptop's CPU / iGPU / NPU)
curl -o act-v2-openvino.zip http://localhost:7860/api/models/c4c3c27f-8c88-4f42-acc0-24468ace3cc6/exports/openvino/download
```

The backend listens only on the laptop. From another machine on the same network, copy the files
instead:

```bash
rsync -avP intel@<station-ip>:~/.local/share/physicalai/datasets/49eee032-9129-48c7-aeac-0d4b491a679b/ ./pick-a-cube/
```

## Dataset "pick a cube"

LeRobot v3 format, recorded with Studio teleoperation (leader → follower) in environment
**`sorting_station`**.

| | |
| --- | --- |
| Robot | SO-101 follower (`SO101_Follower`) |
| Episodes | 30 |
| Frames | 10,092 at 30 fps (≈ 5.6 min) |
| Episode length | 7.8 s – 19.6 s (mean 11.2 s) |
| `observation.state` | 6 × float32: joint positions |
| `action` | 6 × float32: target joint positions (from the leader arm) |
| Joint order | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` |
| Video | AV1 `.mp4`, 640 × 480, one file per camera |

### Tasks

| Task | Episodes |
| --- | --- |
| `rotate the cube 90 degrees clockwise` | 1 – 29 |
| `pick a cube from the purple plate` | 0 only |

So this is effectively a **rotate** dataset: the ROTATE skill for the pipeline in `CLAUDE.md`.
Episode 0 is the only "pick" demo, and it's also the longest (19.6 s). Before training a
language-conditioned policy (SmolVLA / Pi0.5), check whether it was a real pick demo or a test
recording, and remove it in Studio if it doesn't belong.

### Cameras

| Feature | Studio camera | Source | Device |
| --- | --- | --- | --- |
| `observation.images.overhead` | `overhead` | RealSense D415 **348322060655** on the tall tripod, colour | `/dev/video42` (bridge) |
| `observation.images.overhead_depth` | `overhead_depth` | same camera, depth aligned to colour, colourised | `/dev/video40` (bridge) |
| `observation.images.side` | `side` | RealSense D415 **243622061121** on the mini tripod across the table, colour | `/dev/video43` (bridge) |
| `observation.images.side_depth` | `side_depth` | same camera, depth aligned to colour, colourised | `/dev/video41` (bridge) |
| `observation.images.wrist` | `wrist` | Innomaker U20CAM-1080p on the gripper | USB, serial `SN0001` |

All are 640 × 480 at 30 fps, added in Studio as **USB cameras**. The four RealSense streams only exist
while the depth bridge is running:

```bash
cd src/depth_bridge && uv run bridge.py
```

Start the bridge **before** Studio, both for recording and for running a model on the arm. Without it,
`/dev/video40`–`43` have no feed, Studio shows the cameras *Offline*, and opening the environment can
freeze the laptop (see [station setup](station-setup.md#troubleshooting)). Any trained policy expects
these exact five camera names and roughly the same views, so don't move the tripods between
recording and testing.

## Models

Both are **ACT** policies trained in Studio on the "pick a cube" dataset, with all 5 cameras and the
joint state as input.

| | v1 | v2 |
| --- | --- | --- |
| Model ID | `55042544-…` | `c4c3c27f-…` |
| Created | 2026-12-05 03:43 UTC | 2026-12-05 05:07 UTC |
| Training | 1 epoch, 343 steps | 15 epochs, ~16,700 steps |
| Final train loss | 2.88 | 0.15 |
| Validation action error | 14.6 | 11.1 |
| Validation loss | 3.10 | 0.54 |
| Use it? | No, smoke test only | **Yes** |

Settings: `chunk_size` 100, `n_action_steps` 100, `dim_model` 512, learning rate 1e-5, images
letterboxed to 384 × 384.

Exports (in each model folder under `exports/`): **OpenVINO** (134 MB, `act.xml` + `act.bin`), ONNX
(150 MB), Torch (198 MB), ExecuTorch (132 MB). Test one on the arm from Studio's **Models** page →
**Run model**, or outside Studio with [OpenVINO PhysicalAI](https://github.com/openvinotoolkit/physicalai)
(`InferenceModel(...)` on the export folder).

## Robots and calibration

| Studio name | Type | Port | Motor-bus serial |
| --- | --- | --- | --- |
| `erh_follower` | SO-101 follower | `/dev/ttyACM0` | `5C94082093` |
| `erh_leader` | SO-101 leader | `/dev/ttyACM1` | `5C94084978` |

The calibration files are in [`setup/calibration/`](../setup/calibration/). They are copies of
`~/.cache/huggingface/lerobot/calibration/{robots/so_follower,teleoperators/so_leader}/` as of
2026-12-05, taken after the `wrist_roll` shift and motor ID swap described in
[station setup](station-setup.md). To restore them on a fresh laptop:

```bash
C=~/.cache/huggingface/lerobot/calibration
mkdir -p $C/robots/so_follower $C/teleoperators/so_leader
cp setup/calibration/erh_follower.json $C/robots/so_follower/
cp setup/calibration/erh_leader.json   $C/teleoperators/so_leader/
```

A recorded dataset only fits the arms with the same calibration, so recalibrating means re-recording
(or at least re-checking) before you train.

Wrist camera intrinsics (ChArUco, 1280x720) are in [`src/camera_calib/wrist/`](../src/camera_calib/wrist/);
see [its README](../src/camera_calib/README.md). The 32 calibration photos are not in git.

## Rebuilding the station from scratch

1. [Station setup](station-setup.md): drivers, arm ports, motor IDs, calibration (or restore it from
   `setup/calibration/`).
2. [Depth bridge](../src/depth_bridge/README.md): `setup_loopback.sh` once, then `uv run bridge.py`.
3. Start Studio with `setup/studio.sh`, then import the dataset zip and add the five cameras and two arms
   with the names above.
