"""SO-101 kinematics for the real arm: raw ticks <-> radians, URDF forward kinematics, camera-vertical IK.

Frames match the MuJoCo sim exactly (``gripper_link`` == MuJoCo body ``gripper``), and the TCP is the sim's
``gripperframe`` site, so "TCP 10 cm above the table" means the same thing on the arm and in sim.
The camera frame uses the OpenCV convention (x right, y down, z = optical axis), like the hand-eye result.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src" / "camera_calib"))

from so101_handeye import URDFChain  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TICKS_MAX = 4095
DOWN = np.array([0.0, 0.0, -1.0])

URDF = REPO / "src" / "camera_calib" / "so101_new_calib.urdf"
ARM_CALIBRATION = REPO / "setup" / "calibration" / "erh_follower.json"
HANDEYE = REPO / "src" / "camera_calib" / "wrist" / "handeye" / "handeye.json"

# The sim's gripperframe site, in gripper_link (metres).
TCP_IN_GRIPPER = np.array([0.012, -0.00022, -0.09813])
# Wrist camera mount from the sim's SO-101 model (MuJoCo Menagerie), OpenCV camera axes. Used until the
# real hand-eye calibration (camera_calib/so101_handeye.py) exists.
T_GRIPPER_CAMERA_SIM = np.array(
    [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.8419, 0.53963, -0.055],
        [0.0, 0.53963, -0.8419, -0.045],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def load_t_gripper_camera(path: Path | None) -> tuple[np.ndarray, str]:
    path = Path(path) if path else HANDEYE
    if path.exists():
        data = json.loads(path.read_text())
        return np.array(data["T_gripper_camera"]["matrix"]), f"hand-eye ({path.name}, {data.get('method')})"
    return T_GRIPPER_CAMERA_SIM.copy(), "SIM DEFAULT (run camera_calib/so101_handeye.py for the real mount)"


class SO101Kinematics:
    def __init__(
        self,
        calibration: Path = ARM_CALIBRATION,
        T_gripper_camera: np.ndarray = T_GRIPPER_CAMERA_SIM,
        urdf: Path = URDF,
        urdf_limits: bool = False,
    ) -> None:
        self.calib = json.loads(Path(calibration).read_text())
        self.chain = URDFChain(Path(urdf), tip="gripper_link")
        self.T_gc = np.asarray(T_gripper_camera, float)
        self.T_gt = np.eye(4)
        self.T_gt[:3, 3] = TCP_IN_GRIPPER
        self.mid = {j: (self.calib[j]["range_min"] + self.calib[j]["range_max"]) / 2 for j in JOINTS}
        self.sign = {j: -1.0 if self.calib[j].get("drive_mode", 0) else 1.0 for j in JOINTS}
        # joint limits = calibrated range of motion (what the real arm can do); with urdf_limits also the
        # URDF's (the sim's joints stop there; the real wrist_flex goes ~10 deg further)
        import xml.etree.ElementTree as ET

        urdf_lim = {}
        for jt in ET.parse(urdf).getroot().findall("joint"):
            lim = jt.find("limit")
            if lim is not None and jt.get("name") in JOINTS:
                urdf_lim[jt.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
        self.lo, self.hi = {}, {}
        for j in JOINTS:
            a = self.ticks_to_rad(j, self.calib[j]["range_min"])
            b = self.ticks_to_rad(j, self.calib[j]["range_max"])
            ul, uh = urdf_lim.get(j, (-math.pi, math.pi)) if urdf_limits else (-math.pi, math.pi)
            self.lo[j], self.hi[j] = max(min(a, b), ul), min(max(a, b), uh)

    # --- lerobot DEGREES convention: deg = (raw - mid) * 360 / 4095 -----------------
    def ticks_to_rad(self, j: str, raw: float) -> float:
        return self.sign[j] * (raw - self.mid[j]) * 2 * math.pi / TICKS_MAX

    def rad_to_ticks(self, j: str, q: float) -> int:
        return int(round(self.mid[j] + self.sign[j] * q * TICKS_MAX / (2 * math.pi)))

    def q_from_ticks(self, raw: dict[str, int]) -> dict[str, float]:
        return {j: self.ticks_to_rad(j, raw[j]) for j in JOINTS}

    def ticks_from_q(self, q: dict[str, float]) -> dict[str, int]:
        return {j: self.rad_to_ticks(j, q[j]) for j in JOINTS}

    # --- forward kinematics ---------------------------------------------------------
    def fk(self, q: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """(T_base_tcp, T_base_camera)."""
        T_g = self.chain.fk(q)
        return T_g @ self.T_gt, T_g @ self.T_gc

    def cam_tilt_deg(self, q: dict[str, float]) -> float:
        z = self.fk(q)[1][:3, 2]
        return math.degrees(math.acos(np.clip(np.dot(z, DOWN), -1, 1)))

    # --- IK: TCP position + camera optical axis straight down -----------------------
    def _residual(self, q: dict[str, float], p_target: np.ndarray, w_axis: float, axis: np.ndarray) -> np.ndarray:
        T_t, T_c = self.fk(q)
        return np.concatenate([p_target - T_t[:3, 3], w_axis * (axis - T_c[:3, 2])])

    def ik(
        self, p_target: np.ndarray, q_seed: dict[str, float], iters: int = 50, axis: np.ndarray = DOWN
    ) -> tuple[dict[str, float], float, float]:
        """TCP to ``p_target`` with the camera's optical axis along ``axis`` (default straight down).

        Returns (q, position error m, camera tilt from vertical in deg). Damped least squares, numeric Jacobian.
        """
        q = {j: float(np.clip(q_seed[j], self.lo[j], self.hi[j])) for j in JOINTS}
        w_axis, eps, lam = 0.3, 1e-5, 1e-3
        for _ in range(iters):
            e = self._residual(q, p_target, w_axis, axis)
            if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-4:
                break
            J = np.zeros((6, len(JOINTS)))
            for k, j in enumerate(JOINTS):
                qp = dict(q)
                qp[j] += eps
                J[:, k] = -(self._residual(qp, p_target, w_axis, axis) - e) / eps  # d(model)/dq
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            dq *= min(1.0, 0.15 / max(np.abs(dq).max(), 1e-9))  # small steps: stay in one IK branch
            for k, j in enumerate(JOINTS):
                q[j] = float(np.clip(q[j] + dq[k], self.lo[j], self.hi[j]))
        T_t, _ = self.fk(q)
        return q, float(np.linalg.norm(p_target - T_t[:3, 3])), self.cam_tilt_deg(q)

    def ik_multistart(self, p_target: np.ndarray, q_now: dict[str, float], rng: np.random.Generator, starts: int = 30):
        """Best solution over the current joints plus random seeds; prefers small joint motion."""
        best, best_cost = None, np.inf
        seeds = [q_now] + [{j: rng.uniform(self.lo[j], self.hi[j]) for j in JOINTS} for _ in range(starts)]
        for seed in seeds:
            q, err, tilt = self.ik(p_target, seed, iters=150)
            motion = sum(abs(q[j] - q_now[j]) for j in JOINTS)
            cost = err * 1000 + tilt + 0.5 * motion
            if cost < best_cost:
                best, best_cost = (q, err, tilt), cost
        return best
