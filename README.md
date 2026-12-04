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
camera ─► Anomalib (good / defective) ─► choose instruction ─► VLA policy ─► SO-101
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
docs/   documentation
src/    pipeline code (coming soon)
```

## License

Our code is released under the [MIT License](LICENSE). The copied ERH2026 guide belongs to its original authors (Apache-2.0).
