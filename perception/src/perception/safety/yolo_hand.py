"""YOLO hand detector (OpenVINO) as the authority for the safety stop.

A small YOLOv8n hand model (perception/models/hand_yolov8n_ft2, see models/README.md) runs through OpenVINO on the best
available device - NPU first (lowest power, leaves CPU and iGPU to the policy), then GPU, then CPU - and the SAME
debounced stop logic as the colour check sits on top: stop after `trip_frames` positive frames in a row, release after
`clear_s` seconds with no hand. Unlike the colour check it looks at shape and texture, so bowls, cubes and shadows are not
hands. It needs no calibration and the arm may be anywhere; gloves and sleeves are handled by the model, not by colour.

Runtime needs only openvino + opencv + numpy (no ultralytics). Fail-safe: if the model cannot be loaded or compiled on any
device, construction raises (no silent "always safe"), and inference errors are turned into STOP by `GuardRunner`.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .hand_guard import GuardState

DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "models" / "hand_yolov8n_ft2.xml"


@dataclass
class YoloHandConfig:
    model_path: str = os.environ.get("HAND_MODEL", str(DEFAULT_MODEL))
    device: str | None = None  # None = first that works of device_order; or force "NPU" / "GPU" / "CPU"
    device_order: tuple[str, ...] = ("NPU", "GPU", "CPU")
    cpu_threads: int = 2  # CPU fallback only: OpenVINO otherwise grabs every core (~1.7 cores busy at 15 Hz on a laptop)
    cache_dir: str | None = None  # OpenVINO compile cache: NPU/GPU compile takes seconds, a cached start takes ms
    imgsz: int = 640  # the model was trained and exported at 640; a smaller input loses small hands (83 % vs 99 % at 320)
    conf: float = 0.5  # box score needed to count as a hand
    nms_iou: float = 0.5
    min_box_frac: float = 0.0005  # ignore boxes smaller than this share of the frame
    zone: tuple[tuple[float, float], ...] | None = None  # normalised danger-zone polygon; a hand box touching it counts
    trip_frames: int = 2
    clear_s: float = 0.75

    @classmethod
    def with_zone_file(cls, path: str, **kw) -> "YoloHandConfig":
        from perception.tracking import load_roi

        return cls(zone=load_roi(path), **kw)


def pick_device(available: list[str], order: tuple[str, ...], forced: str | None = None) -> list[str]:
    """Devices to try, best first. `available` entries like 'GPU.0' / 'GPU.1' match their family."""
    if forced:
        return [forced]
    out = [d for fam in order for d in available if d == fam or d.startswith(fam + ".")]
    return out or ["CPU"]


class YoloHandGuard:
    """Same interface as HandGuard (`update`, `calibrate`, `calibrated`), so GuardRunner takes either."""

    def __init__(self, cfg: YoloHandConfig | None = None, infer: Callable[[np.ndarray], np.ndarray] | None = None):
        """`infer` (tests): replaces the model; takes the (1,3,S,S) float32 input, returns the (1,5,N) output."""
        self.cfg = cfg or YoloHandConfig()
        self.device = "custom"
        self._infer = infer or self._load()
        self._zone: np.ndarray | None = None
        self._pos_run, self._last_pos_t, self._stopped = 0, None, False
        self.calibrated = True  # nothing to learn; kept so GuardRunner treats both guards alike

    # -- setup -----------------------------------------------------------------------------------------------------
    def _load(self) -> Callable[[np.ndarray], np.ndarray]:
        import openvino as ov  # imported late: the colour check and the tests do not need it

        path = Path(self.cfg.model_path)
        if not path.exists():
            raise FileNotFoundError(f"hand model not found: {path} (set YoloHandConfig.model_path or $HAND_MODEL)")
        core = ov.Core()
        props = {"PERFORMANCE_HINT": "LATENCY"}
        if self.cfg.cache_dir:
            core.set_property({"CACHE_DIR": self.cfg.cache_dir})
        model = core.read_model(str(path))
        s = self.cfg.imgsz
        model.reshape([1, 3, s, s])  # static shapes: the NPU requires them
        errors = []
        for dev in pick_device(core.available_devices, self.cfg.device_order, self.cfg.device):
            try:
                p = dict(props)
                if dev == "CPU" and self.cfg.cpu_threads:
                    p["INFERENCE_NUM_THREADS"] = self.cfg.cpu_threads
                compiled = core.compile_model(model, dev, p)
                request = compiled.create_infer_request()
                request.infer({0: np.zeros((1, 3, s, s), np.float32)})  # warm-up; also proves the device really runs it
                self.device = dev
                break
            except Exception as e:  # try the next device, report all if none works
                errors.append(f"{dev}: {type(e).__name__}: {str(e)[:120]}")
        else:
            raise RuntimeError("hand model could not be compiled on any device: " + "; ".join(errors))

        def infer(x: np.ndarray) -> np.ndarray:
            request.infer({0: x})
            return request.get_output_tensor(0).data

        return infer

    def calibrate(self, frames=None) -> None:  # no-op, for interface compatibility
        pass

    def reset(self) -> None:
        self._pos_run, self._last_pos_t, self._stopped = 0, None, False

    # -- per frame -------------------------------------------------------------------------------------------------
    def detect(self, color: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        """Hand boxes (x0, y0, x1, y1, score) in original pixels, after score filter, size filter and NMS."""
        s, h, w = self.cfg.imgsz, *color.shape[:2]
        r = min(s / w, s / h)
        nw, nh = round(w * r), round(h * r)
        px, py = (s - nw) // 2, (s - nh) // 2
        canvas = np.full((s, s, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = cv2.resize(color, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = np.asarray(self._infer(np.ascontiguousarray(x)))[0]  # (5, N): cx, cy, w, h, score
        keep = out[4] >= self.cfg.conf
        if not keep.any():
            return []
        cx, cy, bw, bh, sc = out[:, keep]
        x0, y0, x1, y1 = (cx - bw / 2 - px) / r, (cy - bh / 2 - py) / r, (cx + bw / 2 - px) / r, (cy + bh / 2 - py) / r
        x0, x1 = np.clip(x0, 0, w), np.clip(x1, 0, w)
        y0, y1 = np.clip(y0, 0, h), np.clip(y1, 0, h)
        big = (x1 - x0) * (y1 - y0) >= self.cfg.min_box_frac * w * h
        x0, y0, x1, y1, sc = x0[big], y0[big], x1[big], y1[big], sc[big]
        if not len(sc):
            return []
        idx = cv2.dnn.NMSBoxes(np.stack([x0, y0, x1 - x0, y1 - y0], 1).tolist(), sc.tolist(), self.cfg.conf, self.cfg.nms_iou)
        return [(float(x0[i]), float(y0[i]), float(x1[i]), float(y1[i]), float(sc[i])) for i in np.asarray(idx).flatten()]

    def update(self, color: np.ndarray, t: float | None = None) -> GuardState:
        t0 = time.perf_counter()
        t = t0 if t is None else t
        h, w = color.shape[:2]
        boxes = self.detect(color)
        zone = self._zone_mask(h, w)
        if zone is not None:
            boxes = [b for b in boxes if self._touches(zone, b, h, w)]
        hand = bool(boxes)

        if hand:
            self._pos_run += 1
            self._last_pos_t = t
            if self._pos_run >= self.cfg.trip_frames:
                self._stopped = True
        else:
            self._pos_run = 0
            if self._stopped and (self._last_pos_t is None or t - self._last_pos_t >= self.cfg.clear_s):
                self._stopped = False
        reason = "" if not self._stopped else ("hand" if hand else "hand (hold-off)")
        best = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if boxes else None
        bbox = (int(best[0]), int(best[1]), int(best[2] - best[0]), int(best[3] - best[1])) if best else None
        area = (best[2] - best[0]) * (best[3] - best[1]) / float(w * h) if best else 0.0
        return GuardState(self._stopped, reason, hand, area, bbox, (time.perf_counter() - t0) * 1e3, t, True,
                          max((b[4] for b in boxes), default=0.0),
                          tuple((int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1]), b[4]) for b in boxes))

    # -- internals -------------------------------------------------------------------------------------------------
    def _zone_mask(self, h: int, w: int) -> np.ndarray | None:
        if not self.cfg.zone:
            return None
        if self._zone is None or self._zone.shape != (h // 4, w // 4):
            m = np.zeros((h // 4, w // 4), np.uint8)
            cv2.fillPoly(m, [(np.array(self.cfg.zone, np.float64) * [w // 4, h // 4]).astype(np.int32)], 1)
            self._zone = m
        return self._zone

    @staticmethod
    def _touches(zone: np.ndarray, b, h: int, w: int) -> bool:
        zh, zw = zone.shape
        x0, x1 = int(b[0] / w * zw), int(np.ceil(b[2] / w * zw))
        y0, y1 = int(b[1] / h * zh), int(np.ceil(b[3] / h * zh))
        return bool(zone[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)].any())
