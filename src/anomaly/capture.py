"""Capture Lego brick images from a camera into an Anomalib folder dataset.

Keys in the preview window:
    g      save frame as good       -> <out>/good/
    d      save frame as defect     -> <out>/defect/
    c      toggle the crop box (only the box is saved)
    q/Esc  quit

Example:
    uv run capture.py --camera 0 --out data/lego --crop 160,80,320,320
"""

import argparse
import time
from pathlib import Path

import cv2


def parse_crop(value: str | None) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    x, y, w, h = (int(v) for v in value.split(","))
    return x, y, w, h


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="0", help="Camera index or /dev/videoN path")
    parser.add_argument("--out", type=Path, default=Path("data/lego"))
    parser.add_argument("--crop", help="x,y,w,h region to save, e.g. 160,80,320,320")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    camera = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")

    dirs = {"good": args.out / "good", "defect": args.out / "defect"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    counts = {k: len(list(d.glob("*.png"))) for k, d in dirs.items()}

    crop = parse_crop(args.crop)
    use_crop = crop is not None

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed")
            break

        view = frame.copy()
        if use_crop and crop:
            x, y, w, h = crop
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(
            view,
            f"good={counts['good']}  defect={counts['defect']}   [g]ood [d]efect [c]rop [q]uit",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
        )
        cv2.imshow("capture", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c") and crop:
            use_crop = not use_crop
        if key in (ord("g"), ord("d")):
            label = "good" if key == ord("g") else "defect"
            out = frame
            if use_crop and crop:
                x, y, w, h = crop
                out = frame[y : y + h, x : x + w]
            path = dirs[label] / f"{label}_{time.strftime('%Y%m%d_%H%M%S')}_{counts[label]:04d}.png"
            cv2.imwrite(str(path), out)
            counts[label] += 1
            print(f"saved {path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
