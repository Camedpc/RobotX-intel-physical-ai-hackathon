# RobotX – Trained policies summary (ERH2026)

As of Dec 6, 2026.

## Summary

Pi0.5 is our best policy: a sort model stopped at about 750 training steps already sorts cubes correctly on the robot. ACT works for flipping cubes, but only when the cube sits on its axis. ACT for random-cube picking and SmolVLA for sorting both failed. Learned rotation was dropped in favour of a deterministic inverse-kinematics camera orbit.

- **Works:** Pi0.5 sort (part-trained), ACT flip (aligned cubes).
- **Failed:** ACT rotate, ACT pick a random cube, SmolVLA sort.
- **Training now on Modal (budget ≤ €80):** Pi0.5 sort on 134 cleaned episodes, Pi0.5 pick on 102 merged episodes, Pi0.5 sort on standard-colour images, plus two cheap ACT runs.

## Trained models

Six models finished training in Physical AI Studio. The ID is the start of the model's Studio ID.

| # | Model ID | Task | Policy | Studio dataset | Hardware | Epochs | Batch | Precision | Image augment | Train time | Why these settings | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 55042544 | Rotate cube in place | ACT | pick a cube (raw) | Laptop Intel Arc iGPU (XPU) | 5 | 8 | FP32 | No | 10 min | Quick test of local Intel GPU training | Failed: not trustworthy enough |
| 2 | c4c3c27f | Rotate cube in place | ACT | pick a cube (raw) | Modal, trainer default GPU | 15 | 8 | bf16 mixed | No | 86 min | Same data as #1, trained 3× longer in the cloud | Failed: dropped together with #1 |
| 3 | e708fe82 | Flip cube | ACT, RGB + depth | flip (raw, 51 eps) | Modal A10G | 15 | 8 | bf16 mixed | No | 2 h 11 min | ACT suits short precise motions; A10G is the cheapest GPU that fits | Good motion; succeeds when the cube is aligned on its axis, poor when rotated |
| 4 | 1305c95e | Pick a random cube | ACT | pick a random cube (raw, 43 eps) | Modal A100-80GB | 15 | 8 | bf16 mixed | No | 69 min | Quick baseline for picking | Very bad: confused plate and cubes when several cubes were present |
| 5 | 8cb2cbc9 | Sort cube by colour | SmolVLA | final sorting (raw, 75 eps) | Modal A100-40GB | 10 | 8 | bf16 mixed | No | 70 min | Small VLA that follows the plate-colour instruction | Failed: mixed up plate colours and missed grasps |
| 6 | 338f78e4 | Sort cube by colour | Pi0.5, full fine-tune | final sorting clean (97 eps) | Modal A100-80GB | 10 planned, stopped at ~750 steps | 32 | bf16 mixed | Yes | 2 h 16 min | Stronger VLA for colour + language; needs ~56 GB GPU memory; stopped because 10 epochs would cost ~€50 | Works: sorts correctly on the robot with OpenVINO on the Arc iGPU |

Settings shared by every run: validation split 10%, data-loader workers on auto, no LoRA (full fine-tune), no SnapFlow, exports to Torch, OpenVINO, ONNX and ExecuTorch.

## Lessons learned

- **Rotate:** a learned rotation was not reliable enough for inspection. A deterministic routine now approaches the cube with inverse kinematics and moves the wrist camera around it.
- **ACT flip:** the motion is learned well. Failures on rotated cubes most likely come from too few off-axis demos (not yet verified in the data). Recording 15–20 episodes with the cube turned 15–45° should help.
- **ACT pick random:** ACT cannot reliably choose between several similar objects. This is why picking moved to Pi0.5 with more data.
- **SmolVLA sort:** too weak to tie the plate colour in the instruction to the right plate. This is why sorting moved to Pi0.5, plus a test with standard-colour images.
- **Pi0.5 sort:** even a short run works on the real robot. A larger vision-language-action model is the right choice for colour-dependent tasks.

## Runs in progress (Modal)

Five runs are running or queued, at about €75 of the €80 budget. Studio runs one job per policy at a time, so the Pi0.5 runs go one after another in the order below. Pi0.5 trains at about 7 s per step with batch 32 on an A100-80GB.

| Order | Job ID | Policy | Studio dataset | GPU | Epochs | Batch | Precision | Image augment | Why these settings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 (running) | 68f97138 | Pi0.5 sort | final sorting clean 134 (RGB) | A100-80GB | 3 | 32 | bf16 mixed | Yes | Model #6 already worked after ~750 steps; 3 epochs (~3,300 steps) gives several times more training within budget |
| 2 (queued) | 5ffe5882 | Pi0.5 pick | pick all merged (RGB, 102 eps) | H100 | 4 | 32 | bf16 mixed | Yes | Smaller dataset than sort, so one more epoch for a similar number of steps |
| 3 (queued) | ef3c40c5 | Pi0.5 sort | final sorting std-colors overhead (79 eps) | A100-80GB | 5 | 32 | bf16 mixed | Yes | Smallest Pi0.5 dataset, so more epochs; tests segmented images |
| — (running) | 41de9ac1 | ACT flip | flip clean (RGB only, 83 eps) | A10G | 40 | 32 | bf16 mixed | Yes | Model #3 was undertrained at 15 epochs; ACT needs many steps; augmentation for robustness to cube position and lighting |
| — (queued) | a90a047d | ACT pick | pick a random cube clean (RGB + depth, 41 eps) | A10G | 80 | 32 | bf16 mixed | Yes | Small dataset, so many epochs; cheap comparison against Pi0.5 pick |

Changes from the first runs: batch 8 → 32 for better GPU use and steadier gradients, image augmentation turned on, cleaned datasets instead of raw ones, and more epochs for ACT.

We will not resume model #6: run 1 retrains the same setup on more data. Studio can only continue a model locally (not on Modal), and only from its weights. Model #6 stays as the demo fallback.

## Parameter choices

Every setting below was either chosen in Studio for a reason or left at the policy library's default.

| Setting | First round (models #1–#5) | Current runs | Why |
| --- | --- | --- | --- |
| Policy | ACT, SmolVLA | Pi0.5 for sort and pick, ACT for flip | Sort and pick depend on colour and the instruction, which needs a vision-language model; SmolVLA was too small and Pi0.5 worked after a short run. Flip is one repeated motion with no colour decision, which suits ACT, and ACT is cheap. |
| Data | Raw recordings | Cleaned: bad episodes dropped, idle start and end trimmed | Idle frames teach the robot to wait and failed demos teach wrong moves. Cleaning is the cheapest improvement. |
| Inputs | ACT flip: RGB + depth | Pi0.5: RGB only; one run on standard-colour images, overhead camera only | Pi0.5 is pretrained on RGB and has no depth input. The standard-colour run tests whether greying out the background fixes colour confusion. Side-view segmentation is poor, and segmentation fails on cream cubes, so those episodes are removed. |
| GPU | A10G, A100 | ACT on A10G; Pi0.5 on A100-80GB or H100 | A full Pi0.5 fine-tune needs about 56 GB, so only 80 GB cards fit. The H100 is about 2× faster for about 1.6× the price. ACT is small, so the cheapest GPU is enough. |
| Batch size | 8 (Studio default) | 32 | Steadier gradients and a busier GPU. 32 fits Pi0.5 on 80 GB; for ACT it gives 4× more samples per step at almost the same step time. |
| Epochs | 5–15 | Pi0.5: 3, 4, 5; ACT: 40, 80 | Pi0.5 costs about 7 s per step, so epochs follow the €80 budget: 3 epochs on 134 episodes is about 3,300 steps, against the ~750 that already worked. Smaller datasets get more epochs for a similar step count. ACT is cheap and usually needs tens of thousands of steps; model #3 was still improving at 15 epochs. |
| Precision | bf16 mixed (#1: FP32 on Intel GPU) | bf16 mixed | About half the memory and faster on NVIDIA GPUs, with no real accuracy loss. Pi0.5 does not fit without it. |
| Image augmentation | Off (default) | On | Random crops, shifts and colour changes make the policy robust to lighting and small position changes; the main defence against overfitting on about 100 episodes. Training loss looks higher as a result. |
| LoRA | Off | Off (full fine-tune) | Full fine-tuning gives the best quality, and the model that worked was a full fine-tune. LoRA would only be worth it to use a cheaper GPU. |
| Validation split | 10% | 10% | Studio default: keeps most data for training and still gives a held-out error to compare runs. |
| Data-loader workers | auto | auto | Studio picks the number from the CPU count. |
| Exports | Torch, OpenVINO, ONNX, ExecuTorch | Same | OpenVINO and its INT8 variant are needed for the Intel CPU, iGPU and NPU benchmarks; the others come free. |

Library defaults left unchanged:

- **Pi0.5:** learning rate 2.5e-5 decaying to 2.5e-6, 1,000 warmup steps, 50-action chunks, whole model trained (vision encoder not frozen). These are Physical Intelligence's fine-tuning values. Model #6 stopped at about 750 steps, before warmup ended, and still sorted well.
- **ACT:** ResNet-18 backbone, 100-action chunks, learning rate 1e-5, VAE on with KL weight 10, as in the original ACT paper.

Not used:

- **RTC (real-time chunking):** an inference feature, not a training one. The physicalai library supports it for Pi0.5, but Studio's runtime only offers synchronous and asynchronous modes.
- **SnapFlow:** distillation for faster inference, left off to keep training simple.
- **Auto-scale batch size:** off, so runs stay comparable.

## Datasets and cleaning

Each dataset was cleaned with the RobotX `src/policy_data` tools: bad episodes removed and idle time at the start and end trimmed.

| Dataset | Raw | Clean | Removed | Notes |
| --- | --- | --- | --- | --- |
| Final sort (`final_sort134_clean`) | 140 eps, 45,850 frames | 134 eps, 39,055 frames (21.7 min) | Episodes 6, 70, 87, 131, 137, 138 | 72 blue-plate and 62 red-plate instructions |
| Final sort, standard colours | 140 eps | 79 eps | Cream-cube episodes (segmentation fails on cream), unannotated episodes, 70, 87 | Overhead camera only; side-view segmentation is poor |
| Flip (`flip_clean`) | 90 eps | 83 eps | Episodes 1, 15, 17, 18, 30, 35, 36 | RGB + depth version and RGB-only version |
| Pick a random cube (`pick_clean`) | 43 eps | 41 eps | Episodes 10, 24 | |
| Pick a cube (`pickcube_clean`) | 97 eps | 61 eps | Rotate episodes 1–29, plus 0, 38, 56, 69, 81, 86, 92 | Start and end trimmed only |
| Pick merged (`pick_all_rgb`) | — | 102 eps | — | Pick random + pick a cube, RGB only, one task instruction |

## Intel and OpenVINO

OpenVINO speeds up inference, not training. Every model is exported from Studio to OpenVINO, then quantised to INT8 with NNCF (`int8_sym`) for deployment on the laptop.

- **Local training on Intel:** ACT trained on the Arc B390 iGPU at about 1.3 s per step with batch 16, with the iGPU at 100%. The iGPU shares system RAM, which limits batch size.
- **Deployment:** Pi0.5 sort already runs on the robot with OpenVINO on the Arc iGPU.
- **Benchmarks for the presentation:** for each finished model, measure PyTorch vs OpenVINO FP vs OpenVINO INT8 on CPU, iGPU and NPU: mean and p95 latency, model size and, if possible, power. Results are not collected yet.

## Next steps

- [ ] Test the new Pi0.5 sort model (134 episodes) on the robot against model #6
- [ ] Test Pi0.5 pick with several cubes on the table
- [ ] Compare Pi0.5 sort on RGB vs on standard colours
- [ ] Record 15–20 flip episodes with the cube rotated 15–45°
- [ ] Export INT8 for each finished model and run the CPU / iGPU / NPU benchmarks
- [ ] Start Studio with `TMPDIR=$HOME/.cache/physicalai-tmp` and keep the depth bridge running: `/tmp` is in RAM and a Pi0.5 download (about 43 GB) fills it

Models #1 and #2 used the same "pick a cube" dataset: #1 was a quick local Intel GPU test, #2 the longer Modal run.
