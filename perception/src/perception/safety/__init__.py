"""Safety: stop the arm when a hand enters the workspace (see docs/SAFETY.md).

`make_guard()` builds the default detector, the YOLO hand model (OpenVINO). The older colour-based check is kept as an
optional, non-default alternative: `make_guard("colour")`.
"""

from .hand_guard import GuardState, HandGuard, HandGuardConfig
from .runner import GuardRunner
from .yolo_hand import YoloHandConfig, YoloHandGuard


def make_guard(kind: str = "yolo", **cfg):
    if kind == "yolo":
        return YoloHandGuard(YoloHandConfig(**cfg))
    if kind == "colour":
        return HandGuard(HandGuardConfig(**cfg))
    raise ValueError(f"unknown guard kind {kind!r} (use 'yolo' or 'colour')")


__all__ = ["GuardRunner", "GuardState", "HandGuard", "HandGuardConfig", "YoloHandConfig", "YoloHandGuard", "make_guard"]
