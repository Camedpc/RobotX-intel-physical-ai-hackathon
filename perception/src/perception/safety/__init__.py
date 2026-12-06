"""Safety checks on the overhead camera.

* Hand in the workspace -> stop the arm (see docs/SAFETY.md): `make_guard()` builds the default detector, the YOLO hand
  model (OpenVINO); the older colour check is an optional, non-default alternative, `make_guard("colour")`.
* Bricks off the plates / out of the arm's reach (`bricks.py`: SafetyMonitor, SafetyConfig, ...), re-exported here so
  `from perception.safety import SafetyMonitor` keeps working.
"""

from .bricks import LIVE_APP_COLOURS, Brick, ObjectTracker, SafetyConfig, SafetyMonitor, SafetyStatus, Tracked, ViewServer, draw
from .hand_guard import GuardState, HandGuard, HandGuardConfig
from .runner import GuardRunner
from .yolo_hand import YoloHandConfig, YoloHandGuard


def make_guard(kind: str = "yolo", **cfg):
    if kind == "yolo":
        return YoloHandGuard(YoloHandConfig(**cfg))
    if kind == "colour":
        return HandGuard(HandGuardConfig(**cfg))
    raise ValueError(f"unknown guard kind {kind!r} (use 'yolo' or 'colour')")


__all__ = ["Brick", "LIVE_APP_COLOURS", "ObjectTracker", "SafetyConfig", "SafetyMonitor", "SafetyStatus", "Tracked", "ViewServer", "draw",
           "GuardRunner", "GuardState", "HandGuard", "HandGuardConfig", "YoloHandConfig", "YoloHandGuard", "make_guard"]
