# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "opencv-python>=4.8",
#   "feetech-servo-sdk",
# ]
# ///
"""Eye-in-hand calibration of the SO-101 wrist camera: where is the camera on the gripper?

The ChArUco board stays fixed (taped) on the table. The arm looks at it from many poses. For each
pose we record the joint positions (-> gripper pose in the robot base frame, by forward kinematics on
the SO-101 URDF) and the board pose in the camera (solvePnP with the wrist camera intrinsics).
``cv2.calibrateHandEye`` then solves for T_gripper_camera.

    # 1. capture (stop Studio from using the follower first)
    uv run src/camera_calib/so101_handeye.py capture --port /dev/ttyACM0 \
        --square-length <measured m> --marker-length <measured m>

    # 2. solve
    uv run src/camera_calib/so101_handeye.py solve --square-length <m> --marker-length <m>

Capture keys:
    F      free the arm (torque off): move it by hand to the next view. HOLD IT.
    SPACE  lock the arm where it is, let it settle, then save photo + joint positions
    Q/ESC  quit: arm returns to its start pose, torque off

Joint angles follow lerobot's convention (degrees = (raw - mid) * 360/4095 with mid = middle of the
calibrated range in ``setup/calibration/erh_follower.json``), which is the zero pose of the
``so101_new_calib`` URDF.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from so101_charuco_calibration import BoardSpec, SO101Arm, make_detector, open_camera

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TICKS_MAX = 4095

# ---------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------


def _rpy_to_R(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx  # URDF: fixed-axis roll, pitch, yaw


def _T(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).ravel()
    return T


class URDFChain:
    """Serial chain from ``base`` to ``tip`` parsed from a URDF (revolute + fixed joints)."""

    def __init__(self, urdf: Path, base: str = "base_link", tip: str = "gripper_link") -> None:
        joints = {}
        for j in ET.parse(urdf).getroot().findall("joint"):
            origin = j.find("origin")
            xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            axis = j.find("axis")
            joints[j.find("child").get("link")] = {
                "name": j.get("name"),
                "type": j.get("type"),
                "parent": j.find("parent").get("link"),
                "origin": _T(_rpy_to_R(*rpy), xyz),
                "axis": np.array([float(v) for v in (axis.get("xyz") if axis is not None else "0 0 1").split()]),
            }
        chain, link = [], tip
        while link != base:
            if link not in joints:
                raise ValueError(f"No path from {base} to {tip} in {urdf}")
            chain.append(joints[link])
            link = joints[link]["parent"]
        self.chain = chain[::-1]

    def fk(self, q: dict[str, float]) -> np.ndarray:
        """Pose of ``tip`` in ``base`` for joint angles ``q`` (radians)."""
        T = np.eye(4)
        for j in self.chain:
            T = T @ j["origin"]
            if j["type"] in ("revolute", "continuous"):
                rvec = j["axis"] / np.linalg.norm(j["axis"]) * q[j["name"]]
                T = T @ _T(cv2.Rodrigues(rvec)[0], [0, 0, 0])
        return T


def ticks_to_radians(raw: dict[str, int], calib: dict) -> dict[str, float]:
    """lerobot DEGREES normalisation, in radians."""
    out = {}
    for name in ARM_JOINTS:
        c = calib[name]
        mid = (c["range_min"] + c["range_max"]) / 2
        v = (raw[name] - mid) * 2 * math.pi / TICKS_MAX
        out[name] = -v if c.get("drive_mode", 0) else v
    return out


# ---------------------------------------------------------------------------
# Board pose
# ---------------------------------------------------------------------------


def load_intrinsics(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    D = fs.getNode("distortion_coefficients").mat()
    size = (int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real()))
    fs.release()
    return K, D, size


def board_pose(board, detector, gray, K, D, min_corners: int):
    """Return (T_cam_board, num_corners, corners, ids, reproj_err_px) or None."""
    corners, ids, _, _ = detector.detectBoard(gray)
    n = 0 if ids is None else len(ids)
    if n < min_corners:
        return None, n, corners, ids, None
    obj, img = board.matchImagePoints(corners, ids)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, n, corners, ids, None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, D, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
    return _T(cv2.Rodrigues(rvec)[0], tvec), n, corners, ids, err


def board_from_args(args) -> BoardSpec:
    return BoardSpec(args.squares[0], args.squares[1], args.square_length, args.marker_length, args.dictionary, False)


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


def cmd_capture(args: argparse.Namespace) -> None:
    spec = board_from_args(args)
    board = spec.build()
    detector = make_detector(board)
    K, D, calib_size = load_intrinsics(Path(args.intrinsics))
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    samples_path = out / "samples.jsonl"
    n_existing = sum(1 for _ in samples_path.open()) if samples_path.exists() else 0

    arm = SO101Arm(args.port)
    start_pose = arm.read_positions()
    pose_path = Path(args.pose)
    if pose_path.exists():
        target = {k: int(v) for k, v in json.loads(pose_path.read_text())["raw_ticks"].items()}
        print(f"Moving to overhead pose {pose_path} ...")
        arm.move_to(target, speed_ticks_per_s=args.speed)
    else:
        arm.hold_current()

    cap = open_camera(args.camera, calib_size[0], calib_size[1], args.fps)
    window = "SO-101 hand-eye capture"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    saved, flash_until, last_dist = 0, 0.0, None

    def fresh_frame():
        for _ in range(5):  # drop buffered frames so the image matches the joint reading
            cap.grab()
        ok, frame = cap.read()
        return frame if ok else None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed")
                break
            if (frame.shape[1], frame.shape[0]) != calib_size:
                raise SystemExit(f"Camera gives {frame.shape[1]}x{frame.shape[0]} but intrinsics are {calib_size}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            T, n, corners, ids, _ = board_pose(board, detector, gray, K, D, args.min_corners)
            view = frame.copy()
            if n > 0:
                cv2.aruco.drawDetectedCornersCharuco(view, corners, ids, (0, 255, 0))
            if T is not None:
                rvec = cv2.Rodrigues(T[:3, :3])[0]
                cv2.drawFrameAxes(view, K, D, rvec, T[:3, 3], spec.square_length * 3)
                last_dist = np.linalg.norm(T[:3, 3])
            lines = [
                f"ARM: {'LOCKED' if arm.torque_on else 'FREE - hold it!'}",
                f"corners: {n}" + (f"   board distance: {last_dist * 100:.1f} cm" if T is not None else ""),
                f"samples: {n_existing + saved}  (aim for 15-25, varied tilts + wrist rolls)",
                "F free   SPACE lock+capture   Q quit",
            ]
            for i, text in enumerate(lines):
                y = 30 + 28 * i
                cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            if time.time() < flash_until:
                cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (0, 255, 0), 8)
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("f"):
                print("Torque OFF - hold the arm and move it to the next view, then press SPACE.")
                arm.set_torque(False)
            elif key == ord(" "):
                if not arm.torque_on:
                    arm.hold_current()
                time.sleep(args.settle)
                frame = fresh_frame()
                raw = arm.read_positions()
                if frame is None:
                    print("Camera read failed")
                    continue
                T, n, *_ = board_pose(board, detector, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), K, D, args.min_corners)
                if T is None:
                    print(f"Skipped: only {n} corners. Arm stays locked; press F to move it.")
                    continue
                name = f"he_{n_existing + saved:03d}.png"
                cv2.imwrite(str(out / "images" / name), frame)
                with samples_path.open("a") as fh:
                    fh.write(json.dumps({"image": name, "raw_ticks": raw}) + "\n")
                saved += 1
                flash_until = time.time() + 0.3
                print(f"Saved {name}: {n} corners, joints {raw}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n{saved} new samples ({n_existing + saved} total) in {samples_path}")
        print("Returning arm to start pose ... (hold it if it was free)")
        arm.move_to(start_pose, speed_ticks_per_s=args.speed)
        arm.set_torque(False)
        arm.close()


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------

METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def _rot_angle_deg(R: np.ndarray) -> float:
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def consistency(T_base_grip: list, T_cam_board: list, T_grip_cam: np.ndarray) -> dict:
    """The board is fixed, so T_base_board must be the same for every sample."""
    T_bb = [Tg @ T_grip_cam @ Tc for Tg, Tc in zip(T_base_grip, T_cam_board)]
    t = np.array([T[:3, 3] for T in T_bb])
    t_mean = t.mean(axis=0)
    t_err = np.linalg.norm(t - t_mean, axis=1)
    # mean rotation via SVD of the summed matrices
    U, _, Vt = np.linalg.svd(sum(T[:3, :3] for T in T_bb))
    R_mean = U @ Vt
    r_err = np.array([_rot_angle_deg(R_mean.T @ T[:3, :3]) for T in T_bb])
    return {
        "T_base_board": _T(R_mean, t_mean),
        "trans_err_mm": t_err * 1000,
        "rot_err_deg": r_err,
    }


def solve(samples: list[tuple[dict, np.ndarray]], chain: URDFChain, calib: dict) -> dict:
    """samples: (raw_ticks, T_cam_board). Returns best result plus all methods."""
    T_base_grip = [chain.fk(ticks_to_radians(raw, calib)) for raw, _ in samples]
    T_cam_board = [T for _, T in samples]
    R_g2b = [T[:3, :3] for T in T_base_grip]
    t_g2b = [T[:3, 3] for T in T_base_grip]
    R_t2c = [T[:3, :3] for T in T_cam_board]
    t_t2c = [T[:3, 3] for T in T_cam_board]

    results = {}
    for name, method in METHODS.items():
        try:
            R, t = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=method)
        except cv2.error as e:
            print(f"{name}: failed ({e.msg if hasattr(e, 'msg') else e})")
            continue
        T_gc = _T(R, t)
        c = consistency(T_base_grip, T_cam_board, T_gc)
        results[name] = {"T_gripper_camera": T_gc, **c}

    # rotation diversity of the gripper (hand-eye needs rotations about >= 2 non-parallel axes)
    max_rel = max(_rot_angle_deg(a[:3, :3].T @ b[:3, :3]) for a in T_base_grip for b in T_base_grip)
    best = min(results, key=lambda k: np.sqrt(np.mean(results[k]["trans_err_mm"] ** 2)))
    return {"best": best, "results": results, "max_relative_rotation_deg": max_rel}


def _pose_summary(T: np.ndarray) -> dict:
    rpy = _R_to_rpy(T[:3, :3])
    return {
        "matrix": T.tolist(),
        "xyz_m": T[:3, 3].tolist(),
        "rpy_rad": list(rpy),
        "rpy_deg": [math.degrees(a) for a in rpy],
        "quat_xyzw": _R_to_quat(T[:3, :3]),
    }


def _R_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    pitch = math.asin(-np.clip(R[2, 0], -1, 1))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def _R_to_quat(R: np.ndarray) -> list[float]:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [x, y, z, w]


def cmd_solve(args: argparse.Namespace) -> None:
    spec = board_from_args(args)
    board = spec.build()
    detector = make_detector(board)
    K, D, _ = load_intrinsics(Path(args.intrinsics))
    chain = URDFChain(Path(args.urdf), tip=args.tip)
    calib = json.loads(Path(args.arm_calibration).read_text())
    data = Path(args.data)

    samples = []
    for line in (data / "samples.jsonl").read_text().splitlines():
        entry = json.loads(line)
        gray = cv2.imread(str(data / "images" / entry["image"]), cv2.IMREAD_GRAYSCALE)
        T, n, _, _, err = board_pose(board, detector, gray, K, D, args.min_corners)
        if T is None:
            print(f"{entry['image']}: skipped ({n} corners)")
            continue
        print(f"{entry['image']}: {n} corners, PnP reprojection {err:.2f} px, board at {np.linalg.norm(T[:3, 3]) * 100:.1f} cm")
        samples.append((entry["raw_ticks"], T))
    if len(samples) < 3:
        raise SystemExit(f"Need at least 3 usable samples, have {len(samples)}")

    out = solve(samples, chain, calib)
    print(f"\n{len(samples)} samples, largest gripper rotation between two samples: {out['max_relative_rotation_deg']:.0f} deg")
    if out["max_relative_rotation_deg"] < 30:
        print("Warning: little rotation between views; tilt and roll the wrist more for a reliable result.")
    print("\nBoard-pose consistency in the robot base frame (lower is better):")
    for name, r in out["results"].items():
        te, re = r["trans_err_mm"], r["rot_err_deg"]
        t = r["T_gripper_camera"][:3, 3] * 1000
        print(
            f"  {name:<10} RMS {np.sqrt(np.mean(te**2)):6.1f} mm  max {te.max():6.1f} mm  "
            f"rot RMS {np.sqrt(np.mean(re**2)):5.2f} deg   camera at [{t[0]:6.1f} {t[1]:6.1f} {t[2]:6.1f}] mm"
        )

    best = out["results"][out["best"]]
    te = best["trans_err_mm"]
    worst = np.argsort(te)[::-1][:3]
    print(f"\nBest: {out['best']}. Worst samples (mm): " + ", ".join(f"#{i} {te[i]:.1f}" for i in worst))

    result = {
        "method": out["best"],
        "frames": {"parent": args.tip, "child": "wrist_camera_optical (x right, y down, z forward)"},
        "T_gripper_camera": _pose_summary(best["T_gripper_camera"]),
        "T_base_board": _pose_summary(best["T_base_board"]),
        "consistency": {
            "trans_rms_mm": float(np.sqrt(np.mean(te**2))),
            "trans_max_mm": float(te.max()),
            "rot_rms_deg": float(np.sqrt(np.mean(best["rot_err_deg"] ** 2))),
        },
        "num_samples": len(samples),
        "max_relative_rotation_deg": out["max_relative_rotation_deg"],
        "all_methods": {k: _pose_summary(v["T_gripper_camera"]) for k, v in out["results"].items()},
        "inputs": {
            "urdf": str(Path(args.urdf).relative_to(REPO)) if Path(args.urdf).resolve().is_relative_to(REPO) else args.urdf,
            "arm_calibration": args.arm_calibration,
            "intrinsics": args.intrinsics,
            "board": spec.__dict__,
        },
    }
    out_path = data / "handeye.json"
    out_path.write_text(json.dumps(result, indent=2))
    tg = result["T_gripper_camera"]
    print(f"\nT_{args.tip}_camera: xyz {np.round(np.array(tg['xyz_m']) * 1000, 1)} mm, rpy {np.round(tg['rpy_deg'], 1)} deg")
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    wrist = HERE / "wrist"

    def common(p):
        g = p.add_argument_group("board (fixed on the table) and camera")
        g.add_argument("--square-length", type=float, required=True, help="MEASURED square side in meters")
        g.add_argument("--marker-length", type=float, required=True, help="MEASURED marker side in meters")
        g.add_argument("--squares", type=int, nargs=2, default=[10, 7], metavar=("X", "Y"))
        g.add_argument("--dictionary", default="DICT_6X6_50")
        g.add_argument("--intrinsics", default=str(wrist / "camera_intrinsics.yaml"))
        g.add_argument("--min-corners", type=int, default=12)
        g.add_argument("--data", "--out", dest="out", default=str(wrist / "handeye"))

    p = sub.add_parser("capture", help="Move the arm around the fixed board and record samples")
    common(p)
    p.add_argument("--port", required=True, help="Follower serial port, e.g. /dev/ttyACM0")
    p.add_argument("--pose", default=str(wrist / "so101_overhead_pose.json"), help="Start view (raw ticks)")
    p.add_argument("--camera", default="wrist")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--speed", type=float, default=500.0)
    p.add_argument("--settle", type=float, default=0.8, help="Seconds to wait after locking before the photo")
    p.set_defaults(func=cmd_capture)

    p = sub.add_parser("solve", help="Compute T_gripper_camera from recorded samples")
    common(p)
    p.add_argument("--urdf", default=str(HERE / "so101_new_calib.urdf"))
    p.add_argument("--tip", default="gripper_link", help="URDF link the camera is mounted on")
    p.add_argument("--arm-calibration", default=str(REPO / "setup" / "calibration" / "erh_follower.json"))
    p.set_defaults(func=cmd_solve)

    args = parser.parse_args()
    if args.command == "solve":
        args.data = args.out
    args.func(args)


if __name__ == "__main__":
    main()
