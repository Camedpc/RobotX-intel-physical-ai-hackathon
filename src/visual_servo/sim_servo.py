"""Simulate the visual-servo approach on the lego_table MuJoCo scene (SO-101 + wrist camera).

    MUJOCO_GL=egl uv run --project src/sim python src/visual_servo/sim_servo.py --video out.mp4
    MUJOCO_GL=egl uv run --project src/sim python src/visual_servo/sim_servo.py --runs 20   # success rate

Phases (gripper kept vertical, pointing down, the whole time):
  INIT     go to the start view (TCP above and beside the brick, like the real overhead photo)
  CENTER   PID on the pixel error between the brick footprint centre and the image centre,
           moving the TCP in the table plane at constant height
  DESCEND  keep centring while lowering until the reference point (TCP by default) is
           ``--height`` above the table (z = 0 of the robot base frame)
  SCAN     hold position and turn the wrist roll through ``--scan-deg`` degrees, saving frames
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sim"))

from detector import DetectorConfig, detect_brick, draw  # noqa: E402
from servo_core import PID  # noqa: E402

ROLL = "wrist_roll"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", ROLL]  # TCP position + camera axis
# The wrist camera is mounted ~33 deg off the gripper axis, so "camera vertical" needs all 5 joints:
# a perfectly vertical gripper is only reachable below ~10 cm on the SO-101 (wrist_flex limit).
SUBSTEPS_PER_CONTROL = 10  # 2 ms physics -> 50 Hz joint targets
DOWN = np.array([0.0, 0.0, -1.0])


# ---------------------------------------------------------------------------
# Kinematics on the MuJoCo model
# ---------------------------------------------------------------------------


class SimArm:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.m, self.d = model, data
        self.scratch = mujoco.MjData(model)
        self.qadr = {n: model.jnt_qposadr[model.joint(n).id] for n in ARM + ["gripper"]}
        self.dadr = {n: model.jnt_dofadr[model.joint(n).id] for n in ARM}
        self.act = {n: model.actuator(n).id for n in ARM + ["gripper"]}
        self.tcp = model.site("gripperframe").id
        self.roll_jnt = model.joint(ROLL).id
        self.cam = model.camera("wrist").id
        self.cam_body = model.cam_bodyid[self.cam]
        self.lo = {n: model.jnt_range[model.joint(n).id][0] for n in ARM}
        self.hi = {n: model.jnt_range[model.joint(n).id][1] for n in ARM}

    def q(self, data=None) -> dict[str, float]:
        data = data or self.d
        return {n: float(data.qpos[a]) for n, a in self.qadr.items()}

    def _cam_axis(self, data) -> np.ndarray:
        """Optical axis of the wrist camera in world (MuJoCo cameras look along their -z)."""
        return -data.cam_xmat[self.cam].reshape(3, 3)[:, 2]

    def ik(self, p_target: np.ndarray, q_seed: dict[str, float], iters: int = 60) -> tuple[dict[str, float], float]:
        """TCP to ``p_target`` with the camera's optical axis pointing straight down."""
        s = self.scratch
        s.qpos[:] = self.d.qpos
        for n, v in q_seed.items():
            s.qpos[self.qadr[n]] = v
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        cols = [self.dadr[n] for n in ARM]
        w_axis = 0.3  # metres per unit of axis error
        err = np.inf
        for _ in range(iters):
            mujoco.mj_kinematics(self.m, s)
            mujoco.mj_comPos(self.m, s)
            mujoco.mj_camlight(self.m, s)
            p = s.site_xpos[self.tcp]
            a = self._cam_axis(s)
            e = np.concatenate([p_target - p, w_axis * (DOWN - a)])
            err = float(np.linalg.norm(e[:3]))
            if err < 1e-4 and np.linalg.norm(e[3:]) < 1e-4:
                break
            mujoco.mj_jacSite(self.m, s, jp, jr, self.tcp)
            Jp = jp[:, cols].copy()
            mujoco.mj_jacBody(self.m, s, jp, jr, self.cam_body)
            Ja = -np.cross(a, jr[:, cols].T).T  # d(axis)/dq = omega x axis
            J = np.vstack([Jp, w_axis * Ja])
            lam = 1e-3
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            dq *= min(1.0, 0.15 / max(np.abs(dq).max(), 1e-9))  # limit the step: stay in one IK branch
            for k, n in enumerate(ARM):
                s.qpos[self.qadr[n]] = np.clip(s.qpos[self.qadr[n]] + dq[k], self.lo[n], self.hi[n])
        mujoco.mj_kinematics(self.m, s)
        self.reached = s.site_xpos[self.tcp].copy()  # where the solution actually puts the TCP
        return self.q(s), err

    def set_targets(self, q: dict[str, float]) -> None:
        for n, v in q.items():
            if n in self.act:
                self.d.ctrl[self.act[n]] = v

    def tcp_pos(self) -> np.ndarray:
        return self.d.site_xpos[self.tcp].copy()

    def cam_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.d.cam_xpos[self.cam].copy(), self.d.cam_xmat[self.cam].reshape(3, 3).copy()

    def tilt_deg(self) -> float:
        """Angle between the camera's optical axis and straight down."""
        return math.degrees(math.acos(np.clip(np.dot(self._cam_axis(self.d), DOWN), -1, 1)))

    def ik_multistart(self, p_target: np.ndarray, rng: np.random.Generator, starts: int = 40) -> tuple[dict[str, float], float]:
        """First solve from random seeds; keep the most accurate solution (then track it with ``ik``)."""
        best, best_cost = None, np.inf
        for _ in range(starts):
            seed = {n: rng.uniform(self.lo[n], self.hi[n]) for n in ARM}
            seed["shoulder_pan"] = math.atan2(p_target[1], p_target[0])
            q, err = self.ik(p_target, seed, iters=200)
            for n in ARM:
                self.scratch.qpos[self.qadr[n]] = q[n]
            mujoco.mj_kinematics(self.m, self.scratch)
            mujoco.mj_camlight(self.m, self.scratch)
            tilt = math.degrees(math.acos(np.clip(np.dot(self._cam_axis(self.scratch), DOWN), -1, 1)))
            margin = min(min(q[n] - self.lo[n], self.hi[n] - q[n]) for n in ARM)  # prefer away from limits
            cost = err * 1000 + tilt - 2 * margin
            if cost < best_cost:
                best, best_cost = (q, err), cost
        return best


# ---------------------------------------------------------------------------
# Episode
# ---------------------------------------------------------------------------


def run_episode(args, seed: int, video_path: Path | None, out_dir: Path | None) -> dict:
    import lego_scene
    from physicalai_mujoco_plugin.scene_registry import get_reset_fn, get_scene

    lego_scene.register()
    model = get_scene("lego_table_rotate").load_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    get_reset_fn("lego_table_rotate")(model, data, rng)
    arm = SimArm(model, data)
    W, H = args.img_w, args.img_h
    renderer = mujoco.Renderer(model, H, W)
    fovy = math.radians(model.cam_fovy[arm.cam])
    f_px = (H / 2) / math.tan(fovy / 2)
    target_px = np.array([W / 2, H / 2]) if args.target_px is None else np.array(args.target_px, float)

    # the brick we approach: the one on the inspection spot (nearest to it)
    import yaml

    layout = yaml.safe_load((HERE.parent / "sim" / "layout.yaml").read_text())
    spot = np.array(layout["inspection_spot"])
    bricks = [model.body(b["name"]).id for b in layout["bricks"]]
    if not args.keep_other_bricks:  # one brick on the table, like the real start photo
        mujoco.mj_forward(model, data)
        target_b = min(bricks, key=lambda b: np.linalg.norm(data.xpos[b][:2] - spot))
        for k, b in enumerate(bricks):
            if b != target_b:
                adr = model.jnt_qposadr[model.body_jntadr[b]]
                data.qpos[adr : adr + 3] = (-0.3 - 0.05 * k, 1.5, 0.02)
        bricks = [target_b]
        # put it where a vertical camera can see it from the start view (the inspection spot is at the
        # inner edge of the camera-vertical workspace and right under the jaws)
        adr = model.jnt_qposadr[model.body_jntadr[target_b]]
        bxy = np.array(args.brick_pos) + rng.uniform(-args.brick_jitter, args.brick_jitter, 2)
        data.qpos[adr : adr + 3] = (bxy[0], bxy[1], 0.025)
        spot = bxy

    # start view: TCP offset from the brick so it sits off-centre in the image (like the real photo)
    off = np.array(args.start_offset) + rng.uniform(-args.start_jitter, args.start_jitter, 3) * np.array([1, 1, 0.3])
    p_target = np.array([spot[0], spot[1], 0.0]) + off
    q0, ik_err = arm.ik_multistart(p_target, np.random.default_rng(seed + 12345))
    if ik_err > 0.005:
        print(f"warning: start pose not reachable with the camera vertical (IK error {ik_err * 1000:.0f} mm)")
    for n, v in q0.items():
        data.qpos[arm.qadr[n]] = v
    q0["gripper"] = args.gripper
    data.qpos[arm.qadr["gripper"]] = args.gripper
    arm.set_targets(q0)
    for _ in range(int(1.0 / model.opt.timestep)):  # settle (bricks drop, arm holds)
        mujoco.mj_step(model, data)

    pid = PID(args.kp, args.ki, args.kd, i_limit=0.05)
    dt = SUBSTEPS_PER_CONTROL * model.opt.timestep
    writer = None
    if video_path is not None:
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter.fourcc(*"mp4v"), 1 / dt, (W * 2, H))
        orbit = mujoco.MjvCamera()
        orbit.lookat[:] = (spot[0], spot[1], 0.08)
        orbit.distance, orbit.elevation, orbit.azimuth = 0.75, -25.0, 135.0
    if out_dir is not None:
        (out_dir / "scan").mkdir(parents=True, exist_ok=True)

    phase, t, prev_px, centered_since, lost_since, filt_px = "CENTER", 0.0, None, None, None, None
    roll0, roll_goal, next_scan_deg = None, None, 0.0
    log, scan_frames = [], 0
    result = {"seed": seed, "success": False, "reason": ""}

    while t < args.timeout:
        renderer.update_scene(data, camera="wrist")
        rgb = renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        det = detect_brick(bgr, DetectorConfig(), prev_px)
        cam_p, cam_R = arm.cam_pose()
        tcp = arm.tcp_pos()
        ref_z = cam_p[2] if args.height_ref == "camera" else tcp[2]

        err_px = None
        if det is not None and prev_px is not None and np.hypot(det.center[0] - prev_px[0], det.center[1] - prev_px[1]) > args.gate_px:
            det = None  # outlier gate: a real brick can't jump that far in one control step
        if det is not None:
            c = np.array(det.center)
            filt_px = c if filt_px is None else args.alpha * c + (1 - args.alpha) * filt_px  # low-pass
            prev_px = det.center
            lost_since = None
            err_px = filt_px - target_px
        else:
            lost_since = lost_since if lost_since is not None else t

        # ---- control ----------------------------------------------------
        if phase in ("CENTER", "DESCEND"):
            if err_px is not None:
                depth = max(cam_p[2] - args.brick_top, 0.03)  # metres from camera to brick top
                e_cam = err_px * depth / f_px  # metric error in the image plane (x right, y down)
                # MuJoCo camera: x right, y up, looking along -z  ->  image v (down) = -y
                e_world = cam_R[:, 0] * e_cam[0] - cam_R[:, 1] * e_cam[1]
                v = pid(e_world[:2], dt)
                speed = np.linalg.norm(v)
                if speed > args.max_speed:
                    v *= args.max_speed / speed
                p_target[:2] += v * dt
                if np.linalg.norm(err_px) < args.center_tol:
                    centered_since = centered_since if centered_since is not None else t
                else:
                    centered_since = None
            elif t - lost_since > args.lost_timeout:
                result["reason"] = f"brick lost in {phase}"
                break

            if phase == "CENTER" and centered_since is not None and t - centered_since > 0.4:
                phase = "DESCEND"
            if phase == "DESCEND":
                goal = args.goal_height + (tcp[2] - ref_z)  # TCP height that puts the reference at --height
                if err_px is None or np.linalg.norm(err_px) < 3 * args.center_tol:  # only descend when roughly centred
                    p_target[2] = max(goal, p_target[2] - args.descend_speed * dt)
                if abs(ref_z - args.goal_height) < 0.003 and centered_since is not None and t - centered_since > 0.5:
                    phase = "SCAN"
                    result["centered_err_px"] = float(np.linalg.norm(err_px)) if err_px is not None else None
                    result["final_height"] = float(ref_z)
                    q_now = arm.q()
                    roll0 = q_now[ROLL]
                    half = math.radians(args.scan_deg) / 2
                    lo, hi = arm.lo[ROLL] + 0.05, arm.hi[ROLL] - 0.05
                    roll_start = max(lo, roll0 - half)
                    roll_goal = min(hi, roll_start + 2 * half)
                    roll_cmd = roll0
                    scan_dir = -1.0
            q_cmd, ik_err = arm.ik(p_target, arm.q())
            if ik_err > 0.003:  # target out of reach: don't let the PID wind it further away
                p_target[:] = arm.reached
                pid.reset()
            arm.set_targets({k: v for k, v in q_cmd.items() if k in ARM})

        elif phase == "SCAN":
            # first swing to roll_start, then sweep to roll_goal, saving a frame every scan_step deg
            step = math.radians(args.scan_speed) * dt
            if scan_dir < 0:
                roll_cmd = max(roll_start, roll_cmd - step)
                if roll_cmd <= roll_start + 1e-6:
                    scan_dir = 1.0
            else:
                roll_cmd = min(roll_goal, roll_cmd + step)
                swept = math.degrees(arm.q()[ROLL] - roll_start)  # actual angle (the joint lags the command)
                if swept >= next_scan_deg:
                    if out_dir is not None:
                        cv2.imwrite(str(out_dir / "scan" / f"scan_{seed}_{int(round(swept)):03d}deg.png"), bgr)
                    scan_frames += 1
                    next_scan_deg += args.scan_step
                if arm.q()[ROLL] >= roll_goal - math.radians(1.0):
                    result["success"] = True
                    result["scan_frames"] = scan_frames
                    break
            arm.set_targets({ROLL: roll_cmd})

        # ---- log + video -------------------------------------------------
        brick_xy = min((data.xpos[b][:2] for b in bricks), key=lambda xy: np.linalg.norm(xy - spot))
        log.append(
            {
                "t": round(t, 3),
                "phase": phase,
                "ex_px": None if err_px is None else round(float(err_px[0]), 1),
                "ey_px": None if err_px is None else round(float(err_px[1]), 1),
                "brick_x": round(float(brick_xy[0]), 4),
                "brick_y": round(float(brick_xy[1]), 4),
                "tcp_x": round(float(tcp[0]), 4),
                "tcp_y": round(float(tcp[1]), 4),
                "tcp_z": round(float(tcp[2]), 4),
                "cam_z": round(float(cam_p[2]), 4),
                "tilt_deg": round(arm.tilt_deg(), 2),
                "roll_deg": round(math.degrees(arm.q()[ROLL]), 1),
                "brick_angle_deg": None if det is None else round(det.angle_deg, 1),
            }
        )
        if writer is not None:
            view = draw(bgr, det, tuple(target_px))
            txt = [
                f"{phase}  t={t:4.1f}s",
                f"err: {'-' if err_px is None else f'{np.linalg.norm(err_px):5.1f}px'}  "
                + f"{args.height_ref} z: {ref_z * 100:5.1f} cm",
                f"tilt {arm.tilt_deg():4.1f} deg  roll {math.degrees(arm.q()[ROLL]):6.1f} deg",
            ]
            for i, s in enumerate(txt):
                cv2.putText(view, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(view, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            renderer.update_scene(data, camera=orbit)
            ext = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            writer.write(np.hstack([view, ext]))
            if out_dir is not None and seed == args.seed and int(t / dt) % int(1.0 / dt) == 0:
                cv2.imwrite(str(out_dir / f"frame_{phase}_{t:04.1f}s.jpg"), np.hstack([view, ext]))

        for _ in range(SUBSTEPS_PER_CONTROL):
            mujoco.mj_step(model, data)
        t += dt
    else:
        result["reason"] = f"timeout in {phase}"

    result["time_s"] = round(t, 2)
    approach = [r["tilt_deg"] for r in log if r["phase"] in ("CENTER", "DESCEND")]
    result["max_tilt_deg"] = max(approach) if approach else float("nan")  # camera tilt while approaching
    result["log"] = log
    if writer is not None:
        writer.release()
    renderer.close()
    return result


def plot(log: list[dict], path: Path) -> None:
    """Pixel error + heights over time, drawn with OpenCV (no matplotlib in the sim venv)."""
    W, H, pad = 900, 420, 50
    img = np.full((H, W, 3), 255, np.uint8)
    ts = np.array([r["t"] for r in log])
    T = max(ts[-1], 1e-3)

    def xy(t, v, vmax, vmin=0.0):
        return int(pad + (W - 2 * pad) * t / T), int(H - pad - (H - 2 * pad) * (v - vmin) / (vmax - vmin))

    cv2.rectangle(img, (pad, pad), (W - pad, H - pad), (0, 0, 0), 1)
    err = np.array([np.hypot(r["ex_px"], r["ey_px"]) if r["ex_px"] is not None else np.nan for r in log])
    emax = np.nanmax(err) if np.any(~np.isnan(err)) else 1
    zs = np.array([r["tcp_z"] for r in log])
    zmax = zs.max() * 1.1
    for i in range(1, len(log)):
        if not np.isnan(err[i - 1]) and not np.isnan(err[i]):
            cv2.line(img, xy(ts[i - 1], err[i - 1], emax), xy(ts[i], err[i], emax), (200, 0, 200), 2)
        cv2.line(img, xy(ts[i - 1], zs[i - 1], zmax), xy(ts[i], zs[i], zmax), (200, 120, 0), 2)
        if log[i]["phase"] != log[i - 1]["phase"]:
            x = xy(ts[i], 0, 1)[0]
            cv2.line(img, (x, pad), (x, H - pad), (150, 150, 150), 1)
            cv2.putText(img, log[i]["phase"], (x + 3, pad + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1)
    cv2.putText(img, f"pixel error (max {emax:.0f}px)", (pad, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 0, 200), 2)
    cv2.putText(img, f"TCP height (max {zmax * 100:.0f}cm)", (pad + 300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 120, 0), 2)
    cv2.putText(img, f"t = 0 .. {T:.1f} s", (W - pad - 120, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=int, default=1, help="Episodes with seeds seed..seed+runs-1")
    p.add_argument("--out", default=str(HERE / "sim_out"))
    p.add_argument("--video", action="store_true", help="Write an MP4 of the first episode (wrist | external view)")
    p.add_argument("--img-w", type=int, default=640)
    p.add_argument("--img-h", type=int, default=480)
    p.add_argument("--target-px", type=float, nargs=2, help="Pixel to centre the brick on (default: image centre)")
    # task
    p.add_argument("--goal-height", type=float, default=0.10, help="Final height above the table (m)")
    p.add_argument("--height-ref", choices=["tcp", "camera"], default="tcp", help="Which point --goal-height is for")
    p.add_argument("--brick-pos", type=float, nargs=2, default=[0.23, 0.07], help="Brick position on the table (m)")
    p.add_argument("--brick-jitter", type=float, default=0.015, help="Random +- on the brick position (m)")
    p.add_argument("--start-offset", type=float, nargs=3, default=[-0.05, -0.05, 0.13], help="Start TCP pos rel. to the brick (m)")
    p.add_argument("--start-jitter", type=float, default=0.015, help="Random +- on the start offset (m)")
    p.add_argument("--brick-top", type=float, default=0.02, help="Approx. brick top height for pixel->metre (m)")
    p.add_argument("--keep-other-bricks", action="store_true", help="Leave the bricks on the source plate")
    p.add_argument("--gripper", type=float, default=0.3, help="Gripper opening (rad) during the approach")
    # controller
    p.add_argument("--kp", type=float, default=2.0)
    p.add_argument("--ki", type=float, default=0.3)
    p.add_argument("--kd", type=float, default=0.05)
    p.add_argument("--max-speed", type=float, default=0.06, help="m/s in the table plane")
    p.add_argument("--descend-speed", type=float, default=0.03, help="m/s")
    p.add_argument("--center-tol", type=float, default=8.0, help="px")
    p.add_argument("--gate-px", type=float, default=60.0, help="ignore detections that jump more than this (px)")
    p.add_argument("--alpha", type=float, default=0.5, help="low-pass on the measured centre (1 = off)")
    p.add_argument("--lost-timeout", type=float, default=1.5, help="s without detection before giving up")
    p.add_argument("--scan-deg", type=float, default=180.0)
    p.add_argument("--scan-speed", type=float, default=45.0, help="deg/s")
    p.add_argument("--scan-step", type=float, default=15.0, help="save a scan frame every N deg")
    p.add_argument("--timeout", type=float, default=30.0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for k in range(args.runs):
        seed = args.seed + k
        t0 = time.time()
        r = run_episode(args, seed, out / f"servo_seed{seed}.mp4" if args.video and k == 0 else None, out)
        with (out / f"log_seed{seed}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r["log"][0].keys()))
            w.writeheader()
            w.writerows(r["log"])
        if k == 0:
            plot(r["log"], out / f"plot_seed{seed}.png")
        results.append(r)
        print(
            f"seed {seed}: {'OK  ' if r['success'] else 'FAIL'} {r['time_s']:5.1f}s sim "
            f"({time.time() - t0:4.1f}s wall)  final err {r.get('centered_err_px', float('nan')) or float('nan'):4.1f}px  "
            f"height {r.get('final_height', float('nan')) * 100 if r.get('final_height') else float('nan'):5.1f}cm  "
            f"cam tilt (approach) {r['max_tilt_deg']:.2f}deg  scan frames {r.get('scan_frames', 0)}  {r['reason']}"
        )
    ok = sum(r["success"] for r in results)
    print(f"\n{ok}/{len(results)} episodes centred, descended to {args.goal_height * 100:.0f} cm and scanned. Output in {out}")


if __name__ == "__main__":
    main()
