# Policies used by the orchestrator

Two Pi0.5 policies, both full fine-tunes trained through Physical AI Studio on Modal (batch 32, bf16-mixed,
image augmentation on, 10 % validation split, no LoRA). Inputs: three 640x480 RGB cameras (`wrist`, `overhead`,
`side`) and 6 joint positions. Outputs: 6 joint targets at 30 Hz.

| Folder | Studio name | Studio model ID | Dataset | Instructions it knows | Training |
| --- | --- | --- | --- | --- | --- |
| [`pi05_flip`](pi05_flip) | Pi0.5 flip | `58136dea-d28c-42ea-9b16-b63728602532` | flip clean, RGB only: 83 episodes, 33,376 frames | `flip side` | 6 epochs, 5,633 steps |
| [`pi05_sort_134ep`](pi05_sort_134ep) | pi05 sort rgb 134ep A100 e3 | `de2dcd35-0c2d-47f2-947b-99468d2fe804` | final sorting clean 134: 134 episodes, 39,055 frames | `sort the inspected cube in the blue plate` (72 eps), `sort the inspected cube in the red plate` (62 eps) | 3 epochs requested; the metrics log ends at step 1,642 |

Demo lengths, used for the rollout time limits in `src/orchestrator/config.toml`: flip 6.7-22.5 s (mean 13.4 s),
sort 4.7-18.2 s (mean 9.7 s).

## What is in git and what is not

In each folder:

- `openvino_manifest.json`: the export's manifest (pre/post-processing, normalisation statistics, camera names)
- `hparams.yaml`, `metrics.csv`: the training settings and the loss / validation log
- `SHA256SUMS`: checksums of the OpenVINO export files

**The weights are not in git.** Each OpenVINO export is 6.1 GB (`pi05.bin` alone is 6.49 GB) and GitHub refuses
files over 100 MB. On the RobotX laptop they are in Studio's model store:

```text
~/.local/share/physicalai/models/<Studio model ID>/exports/openvino/   pi05.xml  pi05.bin  tokenizer.xml  tokenizer.bin  manifest.json
~/.local/share/physicalai/models/<Studio model ID>/exports/torch/      pi05.pt (8.8 GB)
```

After copying an export to another machine, check it from inside the export folder:

```bash
sha256sum -c /path/to/repo/policies/pi05_flip/SHA256SUMS
```

The orchestrator does not read these files itself: it asks Studio to load a model by its ID
(`[policy.flip] model_id`, `[policy.sort] model_id` in the config), so on another machine the model must be
registered in that machine's Studio and the IDs in the config changed to match.
