"""Run an exported OpenVINO Anomalib model on a live camera or a folder of images.

Examples:
    uv run infer.py --model exports/patchcore/weights/openvino/model.xml --camera 0 --device GPU
    uv run infer.py --model exports/patchcore/weights/openvino/model.xml --images data/lego/defect
    uv run infer.py --model ... --images data/lego/good --device NPU --bench 200
"""

import argparse
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
from anomalib.deploy import OpenVINOInferencer

from capture import parse_crop


def predict(inferencer: OpenVINOInferencer, bgr: np.ndarray) -> tuple[float, bool, np.ndarray | None, float]:
    """Return (score, is_defect, anomaly_map, latency_ms) for one BGR frame."""
    h, w = inferencer.input_blob.partial_shape[2:]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if h.is_static and w.is_static:
        rgb = cv2.resize(rgb, (w.get_length(), h.get_length()))
    t0 = time.perf_counter()
    result = inferencer.predict(rgb.astype(np.float32) / 255.0)
    latency = (time.perf_counter() - t0) * 1000
    score = float(np.asarray(result.pred_score).reshape(-1)[0])
    label = bool(np.asarray(result.pred_label).reshape(-1)[0])
    amap = None if result.anomaly_map is None else np.asarray(result.anomaly_map).squeeze()
    return score, label, amap, latency


def overlay(bgr: np.ndarray, amap: np.ndarray | None) -> np.ndarray:
    if amap is None:
        return bgr
    amap = cv2.resize(amap.astype(np.float32), (bgr.shape[1], bgr.shape[0]))
    heat = cv2.applyColorMap(np.uint8(np.clip(amap, 0, 1) * 255), cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 0.6, heat, 0.4, 0)


def run_images(inferencer: OpenVINOInferencer, folder: Path, out: Path | None) -> None:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    latencies, defects = [], 0
    groups: dict[str, list[bool]] = {}
    for p in files:
        bgr = cv2.imread(str(p))
        score, label, amap, ms = predict(inferencer, bgr)
        latencies.append(ms)
        defects += label
        # "missing_stud_0003.png" -> "missing_stud"
        groups.setdefault(p.stem.rsplit("_", 1)[0], []).append(label)
        print(f"{p.name:40s} score={score:.3f} {'DEFECT' if label else 'good'}  {ms:.1f} ms")
        if out:
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / p.name), overlay(bgr, amap))
    if latencies:
        print(f"\n{defects}/{len(files)} flagged as defect | median latency {statistics.median(latencies):.1f} ms")
    if len(groups) > 1:
        for name, labels in sorted(groups.items()):
            print(f"  {name:20s} {sum(labels):4d}/{len(labels):<4d} flagged ({100 * sum(labels) / len(labels):.0f}%)")


def run_bench(inferencer: OpenVINOInferencer, folder: Path, n: int) -> None:
    bgr = cv2.imread(str(next(p for p in sorted(folder.iterdir()) if p.is_file())))
    for _ in range(10):
        predict(inferencer, bgr)
    lat = sorted(predict(inferencer, bgr)[3] for _ in range(n))
    print(
        f"{n} runs: mean {statistics.mean(lat):.2f} ms | p50 {lat[n // 2]:.2f} ms | "
        f"p95 {lat[int(n * 0.95) - 1]:.2f} ms | {1000 / statistics.mean(lat):.1f} FPS"
    )


def run_camera(inferencer: OpenVINOInferencer, camera: str, crop: tuple[int, int, int, int] | None) -> None:
    cap = cv2.VideoCapture(int(camera) if camera.isdigit() else camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {camera}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        roi = frame
        if crop:
            x, y, w, h = crop
            roi = frame[y : y + h, x : x + w]
        score, label, amap, ms = predict(inferencer, roi)
        view = overlay(roi, amap)
        color = (0, 0, 255) if label else (0, 200, 0)
        text = f"{'DEFECT' if label else 'GOOD'} {score:.2f}  {ms:.1f} ms"
        cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("anomaly", view)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="Path to exported model.xml")
    parser.add_argument("--device", default="CPU", help="CPU, GPU, NPU or AUTO")
    parser.add_argument("--camera", help="Camera index or /dev/videoN for live mode")
    parser.add_argument("--crop", help="x,y,w,h region (same as capture.py)")
    parser.add_argument("--images", type=Path, help="Folder of images to score")
    parser.add_argument("--save", type=Path, help="Write heatmap overlays here (images mode)")
    parser.add_argument("--bench", type=int, help="Benchmark N inferences on the first image in --images")
    args = parser.parse_args()

    inferencer = OpenVINOInferencer(path=args.model, device=args.device)
    print(f"Loaded {args.model} on {args.device}")

    if args.images and args.bench:
        run_bench(inferencer, args.images, args.bench)
    elif args.images:
        run_images(inferencer, args.images, args.save)
    elif args.camera is not None:
        run_camera(inferencer, args.camera, parse_crop(args.crop))
    else:
        parser.error("Give --camera or --images")


if __name__ == "__main__":
    main()
