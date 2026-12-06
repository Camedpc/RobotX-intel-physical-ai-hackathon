# PatchCore trained by Anomalib's engine, exported to OpenVINO

Two models that tell a good blue Duplo 2x2 brick from a marked one in the wrist camera's 640x480 video:
PatchCore with a ResNet18 backbone, and PatchCore with a wide-ResNet50 backbone. Both are trained with Anomalib's
`Engine` and exported with Anomalib's OpenVINO exporter (anomalib 2.8.0).

| file | what it does |
| --- | --- |
| `engine_export.py` | builds the dataset, trains, tests, exports. Case 0 = ResNet18, case 1 = wide-ResNet50. |
| `brick_crop.py` | finds the blue brick in a frame and cuts the tight, masked 256 px crop the models see. |
| `manifest.json` | the 25 scans used: 20 good, 5 with a defect. |
| `run_openvino.py` | runs an exported model on a video; needs only openvino, opencv and numpy. |

The model files are not in git (19 MB and 132 MB). The scan videos are not in git either.

## Train and export

`engine_export.py` follows the x-batch contract (`--start A --end B --out DIR`). On the X machines:

```
python xb.py run anomaly/patchcore_engine --script engine_export.py --start 0 --end 2 --chunk 1 \
    --name anom_engine --python "~/venvs/anomalib_cpu/bin/python"
```

Launch it from PowerShell: Git Bash expands `~`. The videos come from the xstore entry `anomsweep_480`.
Anywhere else, set `ANOMSWEEP_DATA` to a folder holding `<scan>/sweep_wrist.mp4` for every scan of the manifest.
The export needs onnx, onnxscript, openvino and protobuf; if they are missing the script installs them into
`/tmp/camille_nuit/pkgs_ov`, outside the home and the environment.

Each case writes `<backbone>/export_openvino/weights/openvino/model.xml` and `model.bin`, `info.json`
(training time, memory size, test figures, thresholds) and `reference.npz` (50 crops with the trained model's
own maps, to check the export against).

Settings: one frame in 24 of the good scans (439 images), 10 % of them held back by Anomalib for its test,
one frame in 10 of the defect scans (253 images) for the test only, memory of about 6,000 patches, layers 2 and 3.
The crops are already tight around the brick, so the pre-processing keeps the whole 256 px image instead of
Anomalib's default centre cut of 224 px.

## Run

```
python anomaly/patchcore_engine/run_openvino.py MODEL_DIR SCAN/sweep_wrist.mp4 --out maps.npz
```

## Measured (2026-12-06)

| | ResNet18 | wide-ResNet50 |
| --- | --- | --- |
| training (one CPU thread) | 7 min | 9 min |
| model file | 19 MB | 132 MB |
| a 258-frame scan on a laptop CPU, all cores | 7.8 s | 39.8 s |
| largest map difference, exported against trained | 0.001 | 0.0007 |
| Anomalib's test, per frame (AUROC) | 0.86 | 0.87 |

## Limits

- The test figure is optimistic: the held-back good frames come from the same scans as the training frames.
- Anomalib's own threshold is not usable. It is set from frames labelled per scan, where every frame of a defect
  scan counts as defective even when the defect is hidden. On a new three-viewpoint scan it flags 258 of 258
  frames (ResNet18) and 247 of 258 (wide-ResNet50). The maps still single out the marked wall once they are
  combined per face of the brick; a decision needs a threshold set per face from good bricks on the same path.
- The fingers of the gripper in front of the brick raise the map: mask them or ignore that zone.
- One colour (blue), five defect scans, nearly all training frames from one brick.
