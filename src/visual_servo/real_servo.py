# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "opencv-python>=4.8",
#   "feetech-servo-sdk",
# ]
# ///
"""Visual servoing on the real SO-101: centre on a brick with the wrist camera, descend, scan.

    # 1. dry run: camera + detection + what the controller WOULD do; the arm never moves
    uv run src/visual_servo/real_servo.py --port /dev/ttyACM0 --dry-run

    # 2. real run (start pose: the saved overhead pose, or --teach to place the arm by hand)
    uv run src/visual_servo/real_servo.py --port /dev/ttyACM0

    # test this exact controller against the MuJoCo sim instead of the arm
    MUJOCO_GL=egl uv run --project src/sim python src/visual_servo/real_servo.py --sim --runs 10

Phases:
  START    arm at the start view (camera looking down at the table, brick in view)
  ALIGN    only with a hand-eye result: turn the camera exactly vertical, TCP stays put
  PROBE    two 1.5 cm moves to MEASURE how the brick moves in the image (image Jacobian). Control uses
           this measurement, so a wrong or missing camera-mount calibration can't drive the arm away.
  CENTER   PID: pixel error -> metres in the table plane -> TCP target -> IK -> joints
  DESCEND  keep centring while lowering the TCP to --goal-height above the table (robot z = 0)
  SCAN     hold, turn the wrist roll through --scan-deg, save a frame every --scan-step degrees
  HOLD     wait: R = return to start pose and release, Q = quit (same)

Keys (in the window): SPACE pause/resume, S or ESC stop (hold position), R return + release, Q quit.
Safety: TCP never commanded below --goal-height (and --min-z), workspace box, joint-speed limit,
IK-failure and following-error stops, lost-brick timeout.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src" / "camera_calib")]

from detector import DetectorConfig, detect_brick, draw  # noqa: E402
from servo_core import PID  # noqa: E402
from so101_kin import ARM_CALIBRATION, JOINTS, SO101Kinematics, load_t_gripper_camera  # noqa: E402

ROLL = "wrist_roll"
INTRINSICS = REPO / "src" / "camera_calib" / "wrist" / "camera_intrinsics.yaml"
START_POSE = HERE / "start_pose.json"  # camera straight down at this pose (set by hand)


# ---------------------------------------------------------------------------
# Backends: same interface for the real arm and for the MuJoCo sim
# ---------------------------------------------------------------------------


class RealBackend:
    name = "real"

    def __init__(self, args, kin: SO101Kinematics) -> None:
        from so101_charuco_calibration import SO101Arm, open_camera

        fs = cv2.FileStorage(str(args.intrinsics), cv2.FILE_STORAGE_READ)
        self.K = fs.getNode("camera_matrix").mat()
        self.D = fs.getNode("distortion_coefficients").mat()
        w, h = int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real())
        fs.release()
        self.arm = SO101Arm(args.port)
        self.cap = open_camera(args.camera, w, h, args.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = self.cap.read()
        if not ok or (frame.shape[1], frame.shape[0]) != (w, h):
            raise SystemExit(f"Camera must give {w}x{h} to match {args.intrinsics}")
        self.dry = args.dry_run
        self.kin = kin
        self._last = time.monotonic()

    def read_ticks(self) -> dict[str, int]:
        return self.arm.read_positions()

    def write_ticks(self, ticks: dict[str, int]) -> None:
        if not self.dry:
            self.arm.write_goal(ticks)

    def frame(self) -> np.ndarray:
        self.cap.grab()  # drop the buffered frame: we want the newest one
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        return frame

    def now(self) -> float:
        return time.monotonic()

    def wait(self, dt: float) -> None:
        """Pace the loop: sleep only what is left of the period (the camera read already takes time)."""
        rest = dt - (time.monotonic() - self._last)
        if rest > 0:
            time.sleep(rest)
        self._last = time.monotonic()

    def hold(self) -> None:
        self.arm.hold_current()  # no motion: goal = present position, torque on

    def move_to(self, ticks: dict[str, int], speed: float) -> None:
        if not self.dry:
            self.arm.move_to(ticks, speed_ticks_per_s=speed)

    def release(self) -> None:
        self.arm.set_torque(False)

    def teach(self) -> None:
        self.arm.set_torque(False)

    def close(self) -> None:
        self.cap.release()
        self.arm.close()


class SimBackend:
    """MuJoCo stand-in for the arm: ticks <-> radians through the same calibration file."""

    name = "sim"

    def __init__(self, args, kin: SO101Kinematics, seed: int) -> None:
        import mujoco
        import yaml

        sys.path.insert(0, str(REPO / "src" / "sim"))
        import lego_scene
        from physicalai_mujoco_plugin.scene_registry import get_reset_fn, get_scene

        lego_scene.register()
        self.mj = mujoco
        self.m = get_scene("lego_table_rotate").load_model()
        self.d = mujoco.MjData(self.m)
        rng = np.random.default_rng(seed)
        get_reset_fn("lego_table_rotate")(self.m, self.d, rng)
        self.kin = kin
        self.qadr = {j: self.m.jnt_qposadr[self.m.joint(j).id] for j in JOINTS}
        self.act = {j: self.m.actuator(j).id for j in JOINTS}
        # one brick on the table at a reachable spot (as in sim_servo.py)
        layout = yaml.safe_load((REPO / "src" / "sim" / "layout.yaml").read_text())
        bricks = [self.m.body(b["name"]).id for b in layout["bricks"]]
        bxy = np.array(args.sim_brick) + rng.uniform(-0.015, 0.015, 2)
        for k, b in enumerate(bricks):
            adr = self.m.jnt_qposadr[self.m.body_jntadr[b]]
            self.d.qpos[adr : adr + 3] = (bxy[0], bxy[1], 0.025) if k == 2 else (-0.3 - 0.05 * k, 1.5, 0.02)
        self.brick = bricks[2]
        # the "user" put the arm in a start view: camera roughly down, brick off-centre
        p0 = np.r_[bxy, 0.0] + np.array([-0.05, -0.05, 0.13]) + rng.uniform(-0.015, 0.015, 3) * [1, 1, 0.3]
        q0, _, _ = SO101Kinematics(ARM_CALIBRATION, self._true_T_gc()).ik_multistart(p0, {j: 0.0 for j in JOINTS}, rng)
        for j in JOINTS:
            self.d.qpos[self.qadr[j]] = q0[j]
            self.d.ctrl[self.act[j]] = q0[j]
        self.renderer = mujoco.Renderer(self.m, 480, 640)
        f = 240 / math.tan(math.radians(self.m.cam_fovy[self.m.camera("wrist").id]) / 2)
        self.K = np.array([[f, 0, 320], [0, f, 240], [0, 0, 1.0]])
        self.D = np.zeros(5)
        self.t = 0.0
        for _ in range(500):
            mujoco.mj_step(self.m, self.d)

    @staticmethod
    def _true_T_gc() -> np.ndarray:
        from so101_kin import T_GRIPPER_CAMERA_SIM

        return T_GRIPPER_CAMERA_SIM

    def read_ticks(self) -> dict[str, int]:
        return self.kin.ticks_from_q({j: float(self.d.qpos[self.qadr[j]]) for j in JOINTS})

    def write_ticks(self, ticks: dict[str, int]) -> None:
        q = self.kin.q_from_ticks({**self.read_ticks(), **ticks})
        for j in ticks:
            self.d.ctrl[self.act[j]] = q[j]

    def frame(self) -> np.ndarray:
        self.renderer.update_scene(self.d, camera="wrist")
        return cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)

    def now(self) -> float:
        return self.t

    def wait(self, dt: float) -> None:
        n = max(1, int(round(dt / self.m.opt.timestep)))
        for _ in range(n):
            self.mj.mj_step(self.m, self.d)
        self.t += n * self.m.opt.timestep

    def hold(self) -> None:
        pass

    def move_to(self, ticks, speed) -> None:
        self.write_ticks({j: ticks[j] for j in JOINTS})
        self.wait(2.0)

    def release(self) -> None:
        pass

    def teach(self) -> None:
        pass

    def close(self) -> None:
        self.renderer.close()


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------


class Stop(Exception):
    pass


def normalized(K, D, px) -> np.ndarray:
    """Undistorted normalised image coordinates (x right, y down) of a pixel."""
    return cv2.undistortPoints(np.array([[px]], np.float64), K, D).reshape(2)


def run(args, backend, kin: SO101Kinematics, T_source: str, out: Path, seed: int = 0, return_ticks: dict | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "scan").mkdir(exist_ok=True)
    K, D = backend.K, backend.D
    have_handeye = not T_source.startswith("SIM DEFAULT") or (backend.name == "sim" and not args.sim_mount_error)
    if not have_handeye and args.start_is_vertical:
        # The user set the start view with the camera looking straight down. That pins the camera's optical
        # axis in the gripper frame, whatever the true mount is: rotate the model's mount so it matches.
        q0 = kin.q_from_ticks(backend.read_ticks())
        R_bg = kin.chain.fk(q0)[:3, :3]
        v = R_bg.T @ np.array([0.0, 0.0, -1.0])  # true optical axis, gripper frame
        c = kin.T_gc[:3, 2]
        axis = np.cross(c, v)
        ang = math.atan2(np.linalg.norm(axis), float(np.dot(c, v)))
        R_fix = cv2.Rodrigues(axis / (np.linalg.norm(axis) + 1e-12) * ang)[0]
        kin.T_gc[:3, :3] = R_fix @ kin.T_gc[:3, :3]
        print(f"camera axis taken from the start view (vertical): model mount corrected by {math.degrees(ang):.0f} deg")
        have_handeye = True
    orient = args.orient if args.orient != "auto" else ("down" if have_handeye else "start")

    frame0 = backend.frame()
    H, W = frame0.shape[:2]
    target_px = np.array(args.target_px if args.target_px else [W / 2, H / 2], float)
    target_n = normalized(K, D, target_px)
    writer = cv2.VideoWriter(str(out / "servo.mp4"), cv2.VideoWriter.fourcc(*"mp4v"), 15, (W, H)) if args.video else None
    log: list[dict] = []
    status = {"phase": "START", "paused": False, "msg": ""}
    show = not args.headless

    start_ticks = backend.read_ticks()
    q_cmd = kin.q_from_ticks(start_ticks)
    T_tcp, T_cam = kin.fk(q_cmd)
    p_target = T_tcp[:3, 3].copy()
    axis_target = np.array([0.0, 0.0, -1.0]) if orient == "down" else T_cam[:3, 2].copy()
    print(f"camera mount: {T_source}\norientation: {orient} (camera tilt now {kin.cam_tilt_deg(q_cmd):.1f} deg per model)")
    print(f"start TCP {np.round(p_target * 100, 1)} cm")

    lo_box, hi_box = np.array(args.box_min), np.array(args.box_max)
    z_floor = max(args.goal_height, args.min_z)
    prev_px, filt_px, det = None, None, None
    last_cmd_time = backend.now()
    # Gravity sag compensation: the servos are position-only (P control), so under load the arm sits
    # ~1-1.5 cm below the command. A slow integral of (commanded - measured) per joint is added to what
    # is sent, so the MEASURED joints end up where the IK wants them (position and camera tilt).
    sag = {j: 0.0 for j in JOINTS}
    sag_on = args.sag_comp > 0 and not args.dry_run
    sag_lim, sag_dead = math.radians(args.sag_max_deg), math.radians(0.2)

    def update_sag(q_meas: dict[str, float], dt: float) -> None:
        if not sag_on:
            return
        for j in JOINTS:
            e = q_cmd[j] - q_meas[j]
            if abs(e) > sag_dead:
                sag[j] = float(np.clip(sag[j] + args.sag_comp * e * dt, -sag_lim, sag_lim))

    def sent(q: dict[str, float]) -> dict[str, int]:
        return kin.ticks_from_q({j: q[j] + sag[j] for j in JOINTS})

    def ik_to(p, seed_q):
        """IK with the chosen orientation constraint; returns (q, pos err)."""
        q, err, _ = kin.ik(p, seed_q, axis=axis_target)
        return q, err

    def command(q_goal: dict[str, float], dt: float) -> None:
        """Rate-limited joint command (max --joint-speed deg/s)."""
        nonlocal q_cmd
        step = math.radians(args.joint_speed) * dt
        q_cmd = {j: q_cmd[j] + float(np.clip(q_goal[j] - q_cmd[j], -step, step)) for j in JOINTS}
        backend.write_ticks(sent(q_cmd))

    def sense():
        """Frame + detection + measured joints; also handles keys and safety checks."""
        nonlocal prev_px, filt_px, det
        frame = backend.frame()
        d = detect_brick(frame, DetectorConfig(), prev_px)
        if d is not None and prev_px is not None and np.hypot(d.center[0] - prev_px[0], d.center[1] - prev_px[1]) > args.gate_px:
            d = None
        if d is not None:
            c = np.array(d.center)
            filt_px = c if filt_px is None else args.alpha * c + (1 - args.alpha) * filt_px
            prev_px = d.center
        det = d
        ticks = backend.read_ticks()
        q_meas = kin.q_from_ticks(ticks)
        update_sag(q_meas, args.dt)
        T_t, T_c = kin.fk(q_meas)
        # following error: commanded vs measured (collision / stall / overload)
        if backend.name == "real" and not args.dry_run:
            lag = max(abs(math.degrees(q_cmd[j] - q_meas[j])) for j in JOINTS)
            if lag > args.max_following_deg:
                raise Stop(f"following error {lag:.0f} deg (blocked or overloaded?)")
        if T_t[2, 3] < args.min_z - 0.01:
            raise Stop(f"TCP at {T_t[2, 3] * 100:.1f} cm, below the floor")
        view = draw(frame, d, tuple(target_px))
        err = None if d is None else filt_px - target_px
        lines = [
            f"{status['phase']}{'  [PAUSED]' if status['paused'] else ''}{'  [DRY RUN]' if args.dry_run else ''}",
            f"err {'-' if err is None else f'{np.linalg.norm(err):5.1f}px'}   TCP z {T_t[2, 3] * 100:5.1f} cm   cam tilt {kin.cam_tilt_deg(q_meas):4.1f} deg",
            status["msg"],
            "SPACE pause  S/ESC stop  R return  Q quit",
        ]
        for i, s in enumerate(lines):
            cv2.putText(view, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(view, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if writer is not None:
            writer.write(view)
        if show:
            cv2.imshow("SO-101 visual servo", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                status["paused"] = not status["paused"]
            elif key in (ord("s"), 27):
                raise Stop("stopped by user")
            elif key in (ord("r"), ord("q")):
                raise Stop("return requested")
        log.append(
            {
                "t": round(backend.now(), 3),
                "phase": status["phase"],
                "ex_px": None if err is None else round(float(err[0]), 1),
                "ey_px": None if err is None else round(float(err[1]), 1),
                "tcp_x": round(float(T_t[0, 3]), 4),
                "tcp_y": round(float(T_t[1, 3]), 4),
                "tcp_z": round(float(T_t[2, 3]), 4),
                "cam_tilt_deg": round(kin.cam_tilt_deg(q_meas), 2),
                "roll_deg": round(math.degrees(q_meas[ROLL]), 1),
                "brick_yaw_deg": None if d is None else round(d.angle_deg, 1),
                **{f"cmd_{j}": round(math.degrees(q_cmd[j]), 2) for j in JOINTS},
            }
        )
        err_n = None if d is None else normalized(K, D, filt_px) - target_n  # undistorted, for control
        return frame, err, q_meas, T_t, T_c, err_n

    def tick():
        nonlocal last_cmd_time
        backend.wait(args.dt)
        now = backend.now()
        dt = max(now - last_cmd_time, 1e-3)
        last_cmd_time = now
        return dt

    def move_tcp(p_goal, max_time=4.0, must=True):
        """Go to a TCP position (orientation constraint as configured) and wait until there."""
        nonlocal p_target
        q_goal, err = ik_to(p_goal, q_cmd)
        if err > 0.004:
            if must:
                raise Stop(f"IK can't reach {np.round(p_goal * 100, 1)} cm (err {err * 1000:.0f} mm)")
            return False
        p_target = p_goal.copy()
        t0 = backend.now()
        while backend.now() - t0 < max_time:
            sense()
            command(q_goal, tick())
            if all(abs(q_goal[j] - q_cmd[j]) < 1e-4 for j in JOINTS):
                break
        # settle: wait until the MEASURED joints are there (servos lag the command), then a few frames
        t0 = backend.now()
        while backend.now() - t0 < 3.0:
            _, _, q_meas, *_ = sense()
            tick()
            if args.dry_run or max(abs(q_meas[j] - q_cmd[j]) for j in JOINTS) < math.radians(0.5):
                break
        for _ in range(8):
            sense()
            tick()
        return True

    result = {"seed": seed, "success": False, "reason": ""}
    try:
        # ---- ALIGN -----------------------------------------------------------
        if orient == "down" and kin.cam_tilt_deg(q_cmd) > 1.0:
            status["phase"] = "ALIGN"
            move_tcp(p_target)

        # ---- PROBE: measure the image Jacobian (px per metre of TCP motion in base x, y) -----
        status["phase"] = "PROBE"
        _, err0, *_ = sense()
        if err0 is None:
            raise Stop("no brick in view at the start")
        p0 = p_target.copy()
        J = np.zeros((2, 2))
        if not args.dry_run:
            # visit centre, +x, -x, +y, -y; fit d(image)/d(TCP xy) by least squares on MEASURED positions
            dps, des = [], []
            for off in ([0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [0, 0]):
                if not move_tcp(p0 + args.probe * np.array([off[0], off[1], 0.0]), must=False):
                    print(f"  probe offset {off} out of reach, skipped")
                    continue
                _, _, _, T_t, _, e_n = sense()
                if e_n is None:
                    raise Stop("brick lost during the probe move")
                dps.append(T_t[:2, 3])
                des.append(e_n)
            dps, des = np.array(dps), np.array(des)
            if len(dps) < 4:
                raise Stop("probe: too few reachable probe points; start further from the robot")
            A = np.c_[dps - dps.mean(axis=0)]
            J = np.linalg.lstsq(A, des - des.mean(axis=0), rcond=None)[0].T  # (2 image) x (2 base)
        _, _, q_meas, T_t, T_c, e_n = sense()
        depth0 = T_c[2, 3] - args.brick_top
        if e_n is None:
            raise Stop("brick lost after the probe")
        # Model prediction of the same Jacobian, as a camera-mount check: back-project the brick at its
        # depth, then for small TCP moves solve the IK and re-project (includes the camera's yaw change).
        n0 = normalized(K, D, filt_px)
        X = T_c @ np.r_[n0[0] * depth0 / 1.0, n0[1] * depth0, depth0, 1.0]  # brick top in base frame (approx.)
        J_model = np.zeros((2, 2))
        model_ok = True
        for k in range(2):
            dp = np.zeros(3)
            dp[k] = 0.005
            proj = []
            for sgn in (+1, -1):
                qk, ik_e = ik_to(T_t[:3, 3] + sgn * dp, q_meas)
                if ik_e > 0.001:
                    model_ok = False
                Xc = np.linalg.inv(kin.fk(qk)[1]) @ X
                proj.append(Xc[:2] / Xc[2])
            J_model[:, k] = (proj[0] - proj[1]) / 0.01
        cosang = np.sum(J * J_model) / (np.linalg.norm(J) * np.linalg.norm(J_model) + 1e-9)
        mount_err = math.degrees(math.acos(np.clip(cosang, -1, 1))) if model_ok else float("nan")  # nan: at reach limit
        result["J_measured"], result["J_model"], result["mount_check_deg"] = J.tolist(), J_model.tolist(), mount_err
        f = K[0, 0]
        print(f"image Jacobian measured [px/cm]: {np.round(J * f / 100, 1).tolist()}  model: {np.round(J_model * f / 100, 1).tolist()}  -> {mount_err:.0f} deg apart")
        if args.dry_run:
            J = J_model  # the arm doesn't move in a dry run, so nothing to measure
            print("  dry run: using the model Jacobian")
        elif abs(np.linalg.det(J)) < 0.2 * np.linalg.norm(J) ** 2 / 2:
            raise Stop("probe: brick motion is degenerate; is the brick tracked?")
        if mount_err > 45:
            if args.start_is_vertical and T_source.startswith("SIM DEFAULT"):
                print("  Expected without hand-eye: the camera's rotation about its own axis is unknown. "
                      "Control uses the measurement; the camera is still kept vertical.")
            else:
                print("  The camera mount in the model looks wrong; control uses the measurement.")
        J_use = J if args.jacobian == "measured" else J_model
        J_inv0 = np.linalg.inv(J_use)

        # ---- CENTER + DESCEND ------------------------------------------------
        pid = PID(args.kp, args.ki, args.kd, i_limit=0.05)
        status["phase"] = "CENTER"
        centered_since, lost_since = None, None
        while True:
            _, err, q_meas, T_t, T_c, err_n = sense()
            dt = tick()
            if status["paused"]:
                pid.reset()
                continue
            now = backend.now()
            if err is None:
                lost_since = lost_since or now
                if now - lost_since > args.lost_timeout:
                    raise Stop(f"brick lost in {status['phase']}")
                if now - lost_since > args.reacquire_after and prev_px is not None:
                    # brick moved (or a bad frame was tracked): forget the gate, take the best detection
                    prev_px, filt_px = None, None
                    pid.reset()
                continue
            lost_since = None
            depth = max(T_c[2, 3] - args.brick_top, 0.03)
            # metric error in base xy: J relates TCP motion to image motion at depth0; scales with depth
            e_world = -(J_inv0 @ err_n) * (depth / depth0)
            v = pid(e_world, dt)
            sp = np.linalg.norm(v)
            if sp > args.max_speed:
                v *= args.max_speed / sp
            p_target[:2] += v * dt
            if np.linalg.norm(err) < args.center_tol:
                centered_since = centered_since or now
            else:
                centered_since = None
            if status["phase"] == "CENTER" and centered_since and now - centered_since > 0.4:
                status["phase"] = "DESCEND"
            if status["phase"] == "DESCEND" and np.linalg.norm(err) < 3 * args.center_tol:
                p_target[2] = max(z_floor, p_target[2] - args.descend_speed * dt)
            p_target = np.clip(p_target, lo_box, hi_box)
            p_target[2] = max(p_target[2], z_floor)
            q_goal, ik_err = ik_to(p_target, q_cmd)
            if ik_err > 0.003:  # out of reach: don't wind the target further
                p_target = kin.fk(q_goal)[0][:3, 3].copy()
                pid.reset()
            command(q_goal, dt)
            status["msg"] = f"target {np.round(p_target * 100, 1)} cm"
            at_floor = p_target[2] <= z_floor + 1e-6 and T_t[2, 3] < z_floor + args.z_tol
            if status["phase"] == "DESCEND" and at_floor and centered_since and now - centered_since > 0.5:
                result["centered_err_px"] = float(np.linalg.norm(err))
                result["final_tcp_z"] = float(T_t[2, 3])
                break
            if backend.name == "sim" and now > args.timeout:
                raise Stop("timeout")

        # ---- SCAN ------------------------------------------------------------
        status["phase"] = "SCAN"
        roll0 = q_cmd[ROLL]
        half = math.radians(args.scan_deg) / 2
        r_lo, r_hi = max(kin.lo[ROLL] + 0.05, roll0 - half), min(kin.hi[ROLL] - 0.05, roll0 + half)
        saved, next_deg = 0, 0.0
        for goal, record in ((r_lo, False), (r_hi, True)):
            while abs(q_cmd[ROLL] - goal) > 1e-4 or (abs(q_meas[ROLL] - goal) > math.radians(1.5) and not args.dry_run):
                frame, _, q_meas, *_ = sense()
                dt = tick()
                if status["paused"]:
                    continue
                step = math.radians(args.scan_speed) * dt
                q_cmd[ROLL] += float(np.clip(goal - q_cmd[ROLL], -step, step))
                backend.write_ticks({ROLL: kin.rad_to_ticks(ROLL, q_cmd[ROLL] + sag[ROLL])})
                swept = math.degrees((q_meas[ROLL] if not args.dry_run else q_cmd[ROLL]) - r_lo)
                if record and swept >= next_deg:
                    cv2.imwrite(str(out / "scan" / f"scan_{seed}_{int(round(swept)):03d}deg.png"), frame)
                    saved += 1
                    next_deg += args.scan_step
                if backend.name == "sim" and backend.now() > args.timeout:
                    raise Stop("timeout in scan")
        result["scan_frames"] = saved
        result["success"] = True

        # ---- HOLD --------------------------------------------------------------
        status["phase"] = "HOLD"
        status["msg"] = "done - R/Q: return to start and release"
        while show and backend.name == "real":
            sense()
            tick()
    except Stop as e:
        result["reason"] = str(e)
        print(f"STOP: {e}")
        backend.hold()
    finally:
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        if log:
            with (out / f"log_{seed}.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(log[0].keys()))
                w.writeheader()
                w.writerows(log)
        if backend.name == "real":
            back = return_ticks or start_ticks
            if args.dry_run:
                input("Dry run done; torque is ON. Hold the arm and press ENTER to release it ")
                backend.release()
            elif result["success"] or "return" in result["reason"] or args.return_on_stop:
                print("Returning to the rest pose ...")
                backend.move_to({**backend.read_ticks(), **back}, args.return_speed)
                backend.release()
                print("Torque released.")
            else:
                print("Holding position (torque ON). Re-run, or hold the arm and power it down.")
    result["log_len"] = len(log)
    (out / f"result_{seed}.json").write_text(json.dumps({k: v for k, v in result.items()}, indent=2, default=float))
    return result


# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", help="Follower serial port, e.g. /dev/ttyACM0")
    p.add_argument("--camera", default="wrist")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--intrinsics", default=str(INTRINSICS))
    p.add_argument("--handeye", help="handeye.json (default: camera_calib/wrist/handeye/handeye.json if present)")
    p.add_argument("--arm-calibration", default=str(ARM_CALIBRATION))
    p.add_argument("--start-pose", default=str(START_POSE), help="Raw-tick pose to start from")
    p.add_argument("--teach", action="store_true", help="Place the arm by hand instead (torque off, then ENTER)")
    p.add_argument("--start-is-vertical", action=argparse.BooleanOptionalAction, default=None,
                   help="The camera looks straight down at the start view (default: yes on the arm without hand-eye)")
    p.add_argument("--dry-run", action="store_true", help="Never write to the motors")
    p.add_argument("--headless", action="store_true", help="No window (no keyboard stop!)")
    p.add_argument("--video", action="store_true", help="Save servo.mp4 of the wrist view")
    p.add_argument("--out", default=str(HERE / "real_out"))
    # task
    p.add_argument("--goal-height", type=float, default=0.10, help="Final TCP height above the table (m)")
    p.add_argument("--min-z", type=float, default=0.08, help="Absolute TCP floor (m)")
    p.add_argument("--box-min", type=float, nargs=3, default=[0.12, -0.25, 0.08], help="Workspace box (m)")
    p.add_argument("--box-max", type=float, nargs=3, default=[0.38, 0.25, 0.30])
    p.add_argument("--target-px", type=float, nargs=2, help="Pixel to centre on (default: image centre)")
    p.add_argument("--brick-top", type=float, default=0.02, help="Brick top height (m), for depth")
    p.add_argument("--orient", choices=["auto", "down", "start"], default="auto",
                   help="Camera axis: 'down' (needs hand-eye), 'start' (keep as placed); auto picks")
    p.add_argument("--jacobian", choices=["measured", "model"], default="measured")
    p.add_argument("--probe", type=float, default=0.015, help="Probe move for the image Jacobian (m)")
    # controller (gentler than the sim defaults)
    p.add_argument("--kp", type=float, default=1.5)
    p.add_argument("--ki", type=float, default=0.2)
    p.add_argument("--kd", type=float, default=0.0)
    p.add_argument("--dt", type=float, default=0.033, help="Control period (s)")
    p.add_argument("--max-speed", type=float, default=0.03, help="m/s in the table plane")
    p.add_argument("--descend-speed", type=float, default=0.02, help="m/s")
    p.add_argument("--joint-speed", type=float, default=40.0, help="Max joint speed, deg/s")
    p.add_argument("--center-tol", type=float, default=10.0, help="px")
    p.add_argument("--gate-px", type=float, default=80.0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--lost-timeout", type=float, default=1.5)
    p.add_argument("--reacquire-after", type=float, default=0.4,
                   help="s without detection before the jump gate is dropped (brick moved)")
    p.add_argument("--z-tol", type=float, default=0.005, help="DESCEND done when TCP below goal + this (m)")
    p.add_argument("--sag-comp", type=float, default=1.5,
                   help="1/s, integral gain of the per-joint gravity sag compensation (0 = off)")
    p.add_argument("--sag-max-deg", type=float, default=8.0, help="Max sag compensation per joint")
    p.add_argument("--max-following-deg", type=float, default=15.0)
    p.add_argument("--scan-deg", type=float, default=180.0)
    p.add_argument("--scan-speed", type=float, default=30.0, help="deg/s")
    p.add_argument("--scan-step", type=float, default=15.0)
    p.add_argument("--return-speed", type=float, default=400.0, help="ticks/s for the return move")
    p.add_argument("--return-on-stop", action="store_true", help="Also return to start after S/ESC or errors")
    # sim stand-in
    p.add_argument("--sim", action="store_true", help="Run against the MuJoCo sim instead of the arm")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sim-brick", type=float, nargs=2, default=[0.23, 0.07])
    p.add_argument("--sim-mount-error", type=float, default=0.0,
                   help="Rotate the model's camera mount by this many degrees about the gripper axis (robustness test)")
    p.add_argument("--timeout", type=float, default=40.0, help="sim only")
    args = p.parse_args()

    T_gc, source = load_t_gripper_camera(Path(args.handeye) if args.handeye else None)
    if args.start_is_vertical is None:
        args.start_is_vertical = not args.sim  # sim: only when asked (its start views are generated)
    if args.sim_mount_error:
        c, s = math.cos(math.radians(args.sim_mount_error)), math.sin(math.radians(args.sim_mount_error))
        T_gc = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) @ T_gc
        source += f" rotated {args.sim_mount_error:+.0f} deg"
    kin = SO101Kinematics(Path(args.arm_calibration), T_gc, urdf_limits=args.sim)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    if args.sim:
        args.headless = True
        results = []
        for k in range(args.runs):
            seed = args.seed + k
            backend = SimBackend(args, kin, seed)
            r = run(args, backend, kin, source, Path(args.out) / f"sim_{stamp}", seed)
            backend.close()
            results.append(r)
            print(f"seed {seed}: {'OK  ' if r['success'] else 'FAIL'} t={backend.now():5.1f}s  "
                  f"err {r.get('centered_err_px', float('nan')):4.1f}px  TCP z {r.get('final_tcp_z', float('nan')) * 100:5.1f}cm  "
                  f"mount check {r.get('mount_check_deg', float('nan')):4.0f}deg  scan {r.get('scan_frames', 0)}  {r['reason']}")
        print(f"\n{sum(r['success'] for r in results)}/{len(results)} OK")
        return

    if not args.port:
        p.error("--port is required (or --sim)")
    if source.startswith("SIM DEFAULT"):
        print("No hand-eye result: camera axis from the start view (assumed vertical), "
              "control from the measured image Jacobian." if args.start_is_vertical else
              "WARNING: no hand-eye result; orientation = 'start', control from the measured image Jacobian.")
    backend = RealBackend(args, kin)
    try:
        rest = backend.read_ticks()  # where the arm was: it goes back here at the end
        if args.teach:
            backend.teach()
            input("Torque OFF: put the arm in the start view (camera down, brick visible), hold it, press ENTER ")
            backend.hold()
        elif Path(args.start_pose).exists() and not args.dry_run:
            target = {k: int(v) for k, v in json.loads(Path(args.start_pose).read_text())["raw_ticks"].items()}
            print(f"Moving to the start pose {args.start_pose} ...")
            backend.move_to(target, args.return_speed)
        else:
            backend.hold()
        run(args, backend, kin, source, Path(args.out) / stamp, return_ticks=rest)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
