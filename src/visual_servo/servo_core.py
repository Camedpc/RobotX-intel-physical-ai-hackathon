"""Pieces shared by the simulation (sim_servo.py) and the real arm (real_servo.py)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PID:
    """PID on a vector error with integral clamping (anti-windup)."""

    kp: float
    ki: float
    kd: float
    i_limit: float
    _i: np.ndarray | None = None
    _prev: np.ndarray | None = None

    def reset(self) -> None:
        self._i, self._prev = None, None

    def __call__(self, err: np.ndarray, dt: float) -> np.ndarray:
        if self._i is None:
            self._i = np.zeros_like(err)
        self._i = np.clip(self._i + err * dt, -self.i_limit, self.i_limit)
        d = np.zeros_like(err) if self._prev is None else (err - self._prev) / dt
        self._prev = err
        return self.kp * err + self.ki * self._i + self.kd * d
