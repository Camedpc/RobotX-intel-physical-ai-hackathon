"""File / webcam sources, so the algorithms can be developed without a RealSense attached."""

from __future__ import annotations

import time
from pathlib import Path

import cv2

from .base import Frame, FrameSource

_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class ImageSource(FrameSource):
    """Repeats one image `repeat` times (the tracker needs a few frames to confirm objects)."""

    def __init__(self, path: str | Path, repeat: int = 10):
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"cannot read image {path}")
        self._img, self._left, self._i, self._id = img, repeat, 0, str(path)

    def read(self) -> Frame | None:
        if self._left <= 0:
            return None
        self._left -= 1
        f = Frame(self._img.copy(), None, time.time(), self._i, self._id)
        self._i += 1
        return f


class VideoSource(FrameSource):
    """A video file or a local camera index (cv2.VideoCapture)."""

    def __init__(self, source: str | int):
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open video source {source!r}")
        self._i, self._id = 0, str(source)
        self._is_file = not isinstance(source, int)

    def read(self) -> Frame | None:
        ok, img = self._cap.read()
        if not ok:
            return None
        # A file's timestamp is its video time (not how fast we decode it); a camera's is wall time.
        ts = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if self._is_file else time.time()
        f = Frame(img, None, ts, self._i, self._id)
        self._i += 1
        return f

    def close(self) -> None:
        self._cap.release()


def open_source(spec: str, repeat: int = 10, **realsense_kwargs) -> FrameSource:
    """'realsense' / 'realsense:<serial>' -> RealSenseSource(**realsense_kwargs);
    '0' -> webcam 0; image path -> ImageSource; anything else -> video file."""
    if spec == "realsense" or spec.startswith("realsense:"):
        from .realsense import RealSenseSource  # lazy: pulls in pyrealsense2 only when asked

        return RealSenseSource(serial=spec.partition(":")[2] or None, **realsense_kwargs)
    if spec.isdigit():
        return VideoSource(int(spec))
    if Path(spec).suffix.lower() in _IMAGE_EXT:
        return ImageSource(spec, repeat)
    return VideoSource(spec)
