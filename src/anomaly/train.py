"""Train an Anomalib model on a Lego folder dataset and export it to OpenVINO.

Expected layout (made by capture.py):
    <data>/good/*.png     normal bricks (used for training + some for testing)
    <data>/defect/*.png   defective bricks (test only; optional)
    <data>/good_test/     good bricks for testing only (optional)

Example:
    uv run train.py --data data/lego --model patchcore
"""

import argparse
import time
from pathlib import Path

import torch
from anomalib.data import Folder
from anomalib.deploy import ExportType
from anomalib.engine import Engine
from anomalib.engine.accelerator import XPUAccelerator
from anomalib.engine.strategy import SingleXPUStrategy
from anomalib.models import EfficientAd, Padim, Patchcore

MODELS = {
    "patchcore": (Patchcore, 1),
    "padim": (Padim, 1),
    "efficient_ad": (EfficientAd, 70),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/lego"))
    parser.add_argument("--model", choices=MODELS, default="patchcore")
    parser.add_argument("--epochs", type=int, help="Override default epochs for the model")
    parser.add_argument(
        "--accelerator", default="auto", help="auto (Intel XPU, else CUDA, else CPU), xpu, gpu (CUDA) or cpu"
    )
    parser.add_argument("--export-dir", type=Path, default=Path("exports"))
    parser.add_argument("--input-size", type=int, default=256, help="Square export resolution")
    parser.add_argument("--int8", action="store_true", help="Also export an INT8 (PTQ) OpenVINO model")
    args = parser.parse_args()

    has_defects = any((args.data / "defect").glob("*"))
    model_cls, default_epochs = MODELS[args.model]

    def make_datamodule(train_batch_size: int, eval_batch_size: int) -> Folder:
        return Folder(
            name="lego",
            root=args.data,
            normal_dir="good",
            abnormal_dir="defect" if has_defects else None,
            # With no real defects yet, Anomalib makes synthetic ones for the test set.
            test_split_mode="from_dir" if has_defects else "synthetic",
            # A good_test/ folder, if present, holds the good test images; else 20% of good/ is held out.
            normal_test_dir="good_test" if (args.data / "good_test").is_dir() else None,
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            num_workers=4,
            seed=42,
        )

    datamodule = make_datamodule(1 if args.model == "efficient_ad" else 16, 16)
    model = model_cls()
    accelerator = args.accelerator
    if accelerator == "auto" and hasattr(torch, "xpu") and torch.xpu.is_available():
        accelerator = "xpu"
    # Lightning does not know the Intel GPU; Anomalib ships the accelerator and strategy for it.
    device = (
        {"accelerator": XPUAccelerator(), "strategy": SingleXPUStrategy()}
        if accelerator == "xpu"
        else {"accelerator": accelerator}
    )
    print(f"Training on: {accelerator}")
    engine = Engine(
        **device,
        devices=1,
        max_epochs=args.epochs or default_epochs,
        default_root_dir="results",
    )

    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=datamodule)
    print(f"Training took {time.perf_counter() - t0:.1f}s")
    engine.test(model=model, datamodule=datamodule)

    # Fully static [1, 3, H, W] input: dynamo otherwise bakes in a batch of 2,
    # and the NPU only runs static shapes anyway.
    static = {
        "input_size": (args.input_size, args.input_size),
        "onnx_kwargs": {"dynamic_axes": {}},
    }
    export_root = args.export_dir / args.model
    path = engine.export(model=model, export_type=ExportType.OPENVINO, export_root=export_root, **static)
    print(f"OpenVINO FP32 model: {path}")
    if args.int8:
        path = engine.export(
            model=model,
            export_type=ExportType.OPENVINO,
            export_root=export_root / "int8",
            compression_type="int8_ptq",
            # Calibration must match the static batch-1 export.
            datamodule=make_datamodule(1, 1),
            **static,
        )
        print(f"OpenVINO INT8 model: {path}")


if __name__ == "__main__":
    main()
