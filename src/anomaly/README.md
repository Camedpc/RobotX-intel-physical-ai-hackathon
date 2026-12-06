# Lego anomaly detection (Anomalib 2.7.0 → OpenVINO)

```
capture.py (real camera) ─┐
                          ├─► data/<set>/{good,good_test,defect}/ ─► train.py ─► exports/<model>/…/model.xml ─► infer.py
../sim/anomaly_data.py ───┘   (good only is trained on)              (Intel XPU,   (OpenVINO, static            (CPU / GPU / NPU)
   (synthetic bricks)                                                 CUDA or CPU)   1x3x256x256)
```

## Setup

Pick the PyTorch build for the machine:

```bash
uv sync --extra xpu
```

`--extra xpu` is for the Intel Core Ultra laptop (Arc iGPU), `--extra cu130` for an NVIDIA GPU,
`--extra cpu` for anything else. `train.py` uses the Intel GPU automatically when it is there.
Check that PyTorch sees it:

```bash
uv run python -c "import torch; print(torch.xpu.is_available())"
```

## 1a. Synthetic data (no robot needed)

From `../sim` (see its README):

```bash
uv run anomaly_data.py
```

Writes `data/sim_bricks/`: 350 good bricks to train on, 150 good test bricks and 60 of each defect
(`missing_stud`, `chipped_corner`, `scratch`, `crack`, `stain`), in 5 sizes, 6 colours, studs up or
on a side, any yaw, random lighting and camera angle. ![samples](../sim/docs/anomaly_samples.jpg)

## 1b. Real data

```bash
uv run capture.py --camera 0 --out data/lego --crop 160,80,320,320
```

`g` saves a good brick, `d` saves a defective one, `q` quits. Use `--crop` to keep only the inspection area.

## 2. Train + export

```bash
uv run train.py --data data/sim_bricks --model patchcore --int8
```

Models: `patchcore` (best default), `padim` (fastest to train), `efficient_ad` (fastest inference, trains for 70 epochs).
A `good_test/` folder, if present, holds the good test images; otherwise 20% of `good/` is held out.
With no `defect/` images, the test set uses Anomalib's synthetic anomalies.

PatchCore keeps the features of every training image in GPU memory (~6 MB each, twice while
building its memory bank): 350 images fit in 8 GB. On the laptop the iGPU shares system RAM.

## 3. Evaluate and run

Per defect type, how many get flagged (and how many good bricks are wrongly flagged):

```bash
uv run infer.py --model exports/patchcore/weights/openvino/model.xml --images data/sim_bricks/defect --save overlays/
```

```bash
uv run infer.py --model exports/patchcore/weights/openvino/model.xml --images data/sim_bricks/good_test
```

Live on a camera, and latency per device (CPU, GPU = Arc iGPU, NPU):

```bash
uv run infer.py --model exports/patchcore/weights/openvino/model.xml --camera 0 --crop 160,80,320,320 --device GPU
```

```bash
uv run infer.py --model exports/patchcore/int8/weights/openvino/model.xml --images data/sim_bricks/good_test --bench 200 --device NPU
```

## Tips for good results

- Train on **good images only**, but make them cover everything that counts as normal:
  every brick colour, size, rotation and position, and the lighting you'll have on demo day.
- Keep the camera and lighting fixed, and crop tightly to the brick so the background doesn't dominate.
- Keep a separate set of defective bricks to check the threshold. Don't train on them.
- Synthetic bricks prove the pipeline and let you compare models; the detector for the demo
  should be trained on real photos (or real + synthetic).
- Export is fully static (batch 1), which the NPU needs.
  The `onnx version_converter … axes_input_to_attribute` traceback during export is harmless.

## Baseline latency (dev PC: i7-13620H + UHD iGPU, PatchCore on 256×256)

| Model           | CPU     | iGPU    |
| --------------- | ------- | ------- |
| PatchCore FP32  | 104 ms  | 133 ms  |
| PatchCore INT8  | 65 ms   | 159 ms  |

Measure again on the Core Ultra, which has an Arc iGPU and an NPU.
