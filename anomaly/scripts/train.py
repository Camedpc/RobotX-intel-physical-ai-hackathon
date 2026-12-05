#!/usr/bin/env python
"""Train an Anomalib model on good crops only, evaluate it, and save a checkpoint (+ optional OpenVINO export).

    python scripts/train.py --data data/green_cube --model padim

Data layout (made by make_dataset.py / make_fake_defects.py):
    good/        training images, normal only
    test_good/   held-out normal images
    defect/      abnormal images used ONLY for evaluation / threshold (fake ones are fine for a smoke test)
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from anomalib.data import Folder  # noqa: E402
from anomalib.deploy import ExportType  # noqa: E402
from anomalib.engine import Engine  # noqa: E402
from anomalib.models import Padim, Patchcore  # noqa: E402

from make_fake_defects import generate  # noqa: E402

MODELS = {"padim": Padim, "patchcore": Patchcore}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/green_cube")
    ap.add_argument("--model", choices=sorted(MODELS), default="padim")
    ap.add_argument("--out", default="runs", help="where checkpoints / exports go")
    ap.add_argument("--accelerator", default="cpu", help="cpu | xpu (Intel GPU, on the hackathon laptop) | mps | auto")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--backbone", default=None, help="feature extractor, e.g. resnet18 | wide_resnet50_2 (model default if omitted)")
    ap.add_argument("--coreset", type=float, default=None, help="PatchCore: fraction of patches kept in the memory bank (default 0.1)")
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. wrn50")
    ap.add_argument("--export-openvino", action="store_true", help="also export model.xml for the OpenVINO inferencer")
    args = ap.parse_args()

    data = Path(args.data).resolve()
    if not any((data / "defect").glob("*.png")):
        print("no defect/ images found -> generating FAKE ones from test_good/ (smoke test only)")
        generate(data)

    dm = Folder(
        name=data.name,
        root=data,
        normal_dir="good",
        normal_test_dir="test_good",
        abnormal_dir="defect",
        train_batch_size=args.batch,
        eval_batch_size=args.batch,
        num_workers=0,  # avoids multiprocessing trouble on macOS
        seed=0,
    )
    kw = {}
    if args.backbone:
        kw["backbone"] = args.backbone
    if args.coreset is not None:
        if args.model != "patchcore":
            raise SystemExit("--coreset is only for --model patchcore")
        kw["coreset_sampling_ratio"] = args.coreset
    model = MODELS[args.model](**kw)
    engine = Engine(accelerator=args.accelerator, default_root_dir=args.out, logger=False, enable_progress_bar=True)

    engine.fit(model=model, datamodule=dm)
    print("\n=== evaluation on held-out good + defect ===")
    engine.test(model=model, datamodule=dm)

    run = Path(args.out) / f"{data.name}_{args.model}{'_' + args.tag if args.tag else ''}"
    run.mkdir(parents=True, exist_ok=True)
    ckpt = run / "model.ckpt"
    engine.trainer.save_checkpoint(ckpt)
    print(f"\ncheckpoint -> {ckpt}")

    if args.export_openvino:
        path = engine.export(model=model, export_type=ExportType.OPENVINO, export_root=run)
        print(f"OpenVINO model -> {path}")

    print(f"\nnext: python scripts/score.py --ckpt {ckpt} --model {args.model} --images {data / 'test_good'} {data / 'defect'}")


if __name__ == "__main__":
    main()
