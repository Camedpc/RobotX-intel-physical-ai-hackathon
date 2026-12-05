# RobotX — Intel Physical AI Hackathon (ERH 2026, Zurich)

> **Stop Simulating, Start Moving: See It. Detect It. Act on It.**

Team RobotX's project for the Intel Physical AI Challenge: a closed-loop system on an **SO-101 robot arm** that inspects tabletop objects (e.g. Duplo bricks), detects the defective ones, and physically sorts them — running entirely on an **Intel Core Ultra AI PC**.

```text
PERCEIVE ──► DETECT ──► REASON ──► EXECUTE ──► OPTIMIZE
cameras      Anomalib    VLA policy  SO-101      OpenVINO on
                                     arm         CPU / iGPU / NPU
```

## Planned pipeline

```text
PICK (ACT) ─► ROTATE (ACT) ⇄ INSPECT (Anomalib) ─► DECIDE (threshold) ─► PLACE (VLA, language instruction)
 from the source plate      several views                                  onto the good / defective plate
```

| Stage    | Tool                                                                                   | Runs on            |
| -------- | -------------------------------------------------------------------------------------- | ------------------ |
| Detect   | [Anomalib](https://github.com/open-edge-platform/anomalib)                             | Intel iGPU / NPU   |
| Act      | Policy trained in [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio) (ACT / SmolVLA / Pi0.5) | Intel iGPU / CPU   |
| Deploy   | [OpenVINO](https://github.com/openvinotoolkit/openvino) + [OpenVINO PhysicalAI](https://github.com/openvinotoolkit/physicalai) | Core Ultra         |

*Design decisions will be documented here as the project progresses.*

## Documentation

- [Challenge instructions](docs/challenge-instructions.md) — what Intel expects
- [ERH2026 guide](docs/ERH2026-guide.md) — setup steps for Studio, Modal, Anomalib, and the judging rubric
- [Station setup](docs/station-setup.md) — drivers, arm motor IDs, calibration, teleop, troubleshooting
- [Training data](docs/training-data.md) — recorded dataset, trained models, cameras, calibration, and how to download them
- [Visual servoing](src/visual_servo/README.md) — centre on a brick with the wrist camera, descend, scan (sim)
- [Camera calibration](src/camera_calib/README.md) — wrist camera intrinsics (ChArUco) and how to redo them
- [Tools overview](docs/tools-overview.md) — short explainer of each component

## Judging rubric (summary)

| Criterion                   | Points |
| --------------------------- | ------ |
| Task success rate           | 25     |
| Intel tech integration      | 25     |
| System efficiency           | 25     |
| Creativity and presentation | 25     |

## Repository layout

```text
docs/          documentation
src/anomaly/   Anomalib defect detection: capture, train (Intel XPU / CUDA / CPU), OpenVINO inference
src/sim/       MuJoCo copy of our table for Physical AI Studio, and synthetic brick images for Anomalib
setup/         station setup: Intel drivers, SO-101 motor IDs, calibration, teleop (arm.sh)
```

## Quickstart on the Intel laptop

Needs [uv](https://docs.astral.sh/uv/). Train the defect detector on synthetic bricks:

```bash
cd src/sim && uv sync && uv run anomaly_data.py
```

```bash
cd src/anomaly && uv sync --extra xpu && uv run train.py --data data/sim_bricks --model patchcore --int8
```

```bash
uv run infer.py --model exports/patchcore/weights/openvino/model.xml --images data/sim_bricks/defect
```

Details: [src/anomaly/README.md](src/anomaly/README.md) and [src/sim/README.md](src/sim/README.md).
Design decisions, status and known pitfalls: [CLAUDE.md](CLAUDE.md).

## License

Our code is released under the [MIT License](LICENSE). The copied ERH2026 guide belongs to its original authors (Apache-2.0).
