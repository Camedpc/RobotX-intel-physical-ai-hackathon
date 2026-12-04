# Tools overview

## Intel Physical AI Studio
Web app (UI on `localhost:3000`, backend on `localhost:7860`) for the **"learn to move"** part:

1. **Configure hardware** — project → robots (SO-101 leader + follower) → cameras → environment. Arm calibration.
2. **Record demonstrations** — teleoperate the follower with the leader arm; Studio records camera frames + joint states as episodes.
3. **Train a policy** — ACT, SmolVLA or Pi0.5, on cloud GPUs via **Modal**.
4. **Test & export** — "Run model" on the real arm; export to OpenVINO, ONNX, PyTorch, ExecuTorch.

Studio does **not** do anomaly detection.

## VLA (Vision-Language-Action) policies
Models that take **camera images + a text instruction** and output **robot actions**.

| Policy      | Language input | Notes                                    |
| ----------- | -------------- | ---------------------------------------- |
| **ACT**     | No             | Images → actions; small and fast         |
| **SmolVLA** | Yes            | Compact VLA; needs a Hugging Face token  |
| **Pi0.5**   | Yes            | Larger VLA; needs a Hugging Face token   |

Language-conditioned policies let the detection result change the instruction (e.g. *"put the brick in the left bin"*).
With ACT, the routing must happen another way (e.g. one policy per action).

## Anomalib
Library for visual anomaly detection. Most models train on **good images only** and flag anything unusual.

| Model       | Notes                                        |
| ----------- | -------------------------------------------- |
| PaDiM       | Simplest, ~1 min training                    |
| PatchCore   | Very good results, 3–5 min                   |
| Dinomaly    | State of the art, long training              |
| EfficientAd | Fast inference                               |
| FoundAD     | New, reportedly good for few-shot            |

Install in its own venv; train on the laptop's Intel GPU (XPU); export to OpenVINO.

## OpenVINO
Intel's inference toolkit: converts and optimizes models to run on the Core Ultra's **CPU, iGPU, or NPU**.
**OpenVINO PhysicalAI** (`InferenceModel(...)`) runs exported Studio policies outside the UI.

## Modal
Cloud GPU platform used by Studio for training ($100 credit per participant). Jobs bill until they finish — even with Studio closed. Max 24 h per job.
