# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "opencv-python>=4.8",
#   "feetech-servo-sdk",
# ]
# ///
"""Lock an SO-101 arm in an overhead pose and calibrate its camera with a ChArUco board.

The arm is driven in raw servo ticks (no lerobot calibration file needed). The
first run starts in TEACH mode: torque is off, you move the arm by hand until
the camera looks down at the table, then press ``L`` to lock it. The pose is
saved to a JSON file, and later runs move the arm back to it automatically.

Usage (run with uv, it installs the GUI build of OpenCV in an isolated env):

    # 1. Print a board (or use one you already have; pass matching --squares etc.)
    uv run src/camera_calib/so101_charuco_calibration.py board --out charuco_board.png

    # 2. Lock the arm and take photos of the board (stop Studio from using the arm first)
    uv run src/camera_calib/so101_charuco_calibration.py capture --port /dev/ttyACM0

    # 3. Calibrate from the saved photos (board defaults = our printed board: 10x7, DICT_6X6_50)
    uv run src/camera_calib/so101_charuco_calibration.py calibrate --images src/camera_calib/wrist/images

Keys in the capture window:
    L      lock / unlock the arm (lock saves the pose file)
    SPACE  save the current frame to <out>/images/
    Q/ESC  quit: move the arm back to its start pose and release torque
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# SO-101 arm (Feetech STS3215, raw ticks)
# ---------------------------------------------------------------------------

MOTORS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}
FULL_TURN_MOTORS = {"wrist_roll"}  # interpolated along the shortest path
TICKS_PER_TURN = 4096

ADDR_TORQUE_ENABLE = 40
ADDR_GOAL_POSITION = 42
ADDR_PRESENT_POSITION = 56


class SO101Arm:
    """Minimal raw-tick driver for an SO-101 follower arm."""

    def __init__(self, port: str, baudrate: int = 1_000_000) -> None:
        import scservo_sdk as scs

        self._scs = scs
        self.port = scs.PortHandler(port)
        if not self.port.openPort():
            raise RuntimeError(f"Could not open serial port {port}")
        if not self.port.setBaudRate(baudrate):
            raise RuntimeError(f"Could not set baudrate {baudrate} on {port}")
        self.packet = scs.PacketHandler(0)  # STS series uses protocol 0
        self.torque_on = False

        missing = [name for name, mid in MOTORS.items() if self.packet.ping(self.port, mid)[1] != scs.COMM_SUCCESS]
        if missing:
            self.port.closePort()
            raise RuntimeError(f"Motors not responding on {port}: {missing}. Is this the follower arm and is it powered?")

    def read_positions(self, retries: int = 3) -> dict[str, int]:
        scs = self._scs
        for _ in range(retries):
            group = scs.GroupSyncRead(self.port, self.packet, ADDR_PRESENT_POSITION, 2)
            for mid in MOTORS.values():
                group.addParam(mid)
            if group.txRxPacket() != scs.COMM_SUCCESS:
                continue
            if all(group.isAvailable(mid, ADDR_PRESENT_POSITION, 2) for mid in MOTORS.values()):
                return {name: int(group.getData(mid, ADDR_PRESENT_POSITION, 2)) & 0x0FFF for name, mid in MOTORS.items()}
        raise RuntimeError("Failed to read motor positions")

    def write_goal(self, goal: dict[str, int]) -> None:
        scs = self._scs
        group = scs.GroupSyncWrite(self.port, self.packet, ADDR_GOAL_POSITION, 2)
        for name, value in goal.items():
            v = int(round(value)) % TICKS_PER_TURN if name in FULL_TURN_MOTORS else int(np.clip(round(value), 0, 4095))
            group.addParam(MOTORS[name], [scs.SCS_LOBYTE(v), scs.SCS_HIBYTE(v)])
        group.txPacket()

    def set_torque(self, enabled: bool) -> None:
        scs = self._scs
        group = scs.GroupSyncWrite(self.port, self.packet, ADDR_TORQUE_ENABLE, 1)
        for mid in MOTORS.values():
            group.addParam(mid, [1 if enabled else 0])
        for _ in range(3):  # torque packets are not acknowledged; send a few times
            group.txPacket()
            time.sleep(0.01)
        self.torque_on = enabled

    def hold_current(self) -> dict[str, int]:
        """Enable torque at the current position (no motion)."""
        pos = self.read_positions()
        self.write_goal(pos)
        self.set_torque(True)
        return pos

    def move_to(self, target: dict[str, int], speed_ticks_per_s: float = 500.0, min_duration: float = 1.5) -> None:
        """Smoothly interpolate from the current position to ``target``."""
        start = self.read_positions()
        if not self.torque_on:
            self.write_goal(start)
            self.set_torque(True)
        deltas = {}
        for name in MOTORS:
            d = target[name] - start[name]
            if name in FULL_TURN_MOTORS:
                d = (d + TICKS_PER_TURN // 2) % TICKS_PER_TURN - TICKS_PER_TURN // 2
            deltas[name] = d
        duration = max(min_duration, max(abs(d) for d in deltas.values()) / speed_ticks_per_s)
        rate = 50.0
        steps = max(1, int(duration * rate))
        for i in range(1, steps + 1):
            s = i / steps
            s = s * s * (3 - 2 * s)  # smoothstep easing
            self.write_goal({n: start[n] + deltas[n] * s for n in MOTORS})
            time.sleep(1.0 / rate)
        self.write_goal(target)
        time.sleep(0.3)

    def close(self) -> None:
        self.port.closePort()


# ---------------------------------------------------------------------------
# ChArUco board + calibration
# ---------------------------------------------------------------------------


@dataclass
class BoardSpec:
    squares_x: int
    squares_y: int
    square_length: float
    marker_length: float
    dictionary: str
    legacy: bool

    def build(self) -> cv2.aruco.CharucoBoard:
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        board = cv2.aruco.CharucoBoard(
            (self.squares_x, self.squares_y), self.square_length, self.marker_length, dictionary
        )
        board.setLegacyPattern(self.legacy)
        return board


def add_board_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("ChArUco board (must match the printed board)")
    g.add_argument("--squares", type=int, nargs=2, default=[10, 7], metavar=("X", "Y"), help="Squares along X and Y")
    g.add_argument("--square-length", type=float, default=0.030, help="Square side in meters (measure your print!)")
    g.add_argument("--marker-length", type=float, default=0.022, help="Marker side in meters")
    g.add_argument("--dictionary", default="DICT_6X6_50", help="ArUco dictionary name, e.g. DICT_4X4_50")
    g.add_argument("--legacy", action="store_true", help="Board made with OpenCV < 4.6 or calib.io (legacy pattern)")


def board_from_args(args: argparse.Namespace) -> BoardSpec:
    return BoardSpec(args.squares[0], args.squares[1], args.square_length, args.marker_length, args.dictionary, args.legacy)


def make_detector(board: cv2.aruco.CharucoBoard) -> cv2.aruco.CharucoDetector:
    """ChArUco detector tuned for small, slightly blurry markers (wide-angle wrist cam)."""
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMax = 63
    params.adaptiveThreshConstant = 7
    params.perspectiveRemovePixelPerCell = 10
    params.perspectiveRemoveIgnoredMarginPerCell = 0.2
    params.errorCorrectionRate = 1.0
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), params)


def detect(detector: cv2.aruco.CharucoDetector, gray: np.ndarray):
    corners, ids, marker_corners, marker_ids = detector.detectBoard(gray)
    return corners, ids, marker_corners, marker_ids


def calibrate(board: cv2.aruco.CharucoBoard, samples: list[tuple[np.ndarray, np.ndarray]], image_size: tuple[int, int]):
    obj_points, img_points = [], []
    for corners, ids in samples:
        obj, img = board.matchImagePoints(corners, ids)
        if obj is None or len(obj) < 6:
            continue
        obj_points.append(obj.astype(np.float32))
        img_points.append(img.astype(np.float32))
    if len(obj_points) < 5:
        raise ValueError(f"Need at least 5 usable views, have {len(obj_points)}")

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, image_size, None, None)
    per_view = []
    for obj, img, rvec, tvec in zip(obj_points, img_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1)))))
    return {"rms": float(rms), "K": K, "dist": dist, "per_view_error": per_view, "num_views": len(obj_points)}


def save_calibration(result: dict, image_size: tuple[int, int], spec: BoardSpec, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = image_size
    fs = cv2.FileStorage(str(out_dir / "camera_intrinsics.yaml"), cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", w)
    fs.write("image_height", h)
    fs.write("camera_matrix", result["K"])
    fs.write("distortion_coefficients", result["dist"])
    fs.write("rms_reprojection_error", result["rms"])
    fs.write("num_views", result["num_views"])
    fs.release()
    payload = {
        "image_width": w,
        "image_height": h,
        "camera_matrix": result["K"].tolist(),
        "distortion_coefficients": result["dist"].ravel().tolist(),
        "rms_reprojection_error": result["rms"],
        "per_view_error": result["per_view_error"],
        "num_views": result["num_views"],
        "board": spec.__dict__,
    }
    (out_dir / "camera_intrinsics.json").write_text(json.dumps(payload, indent=2))
    print(f"\nRMS reprojection error: {result['rms']:.3f} px over {result['num_views']} views")
    print("Camera matrix:\n", np.array2string(result["K"], precision=2, suppress_small=True))
    print("Distortion:", np.array2string(result["dist"].ravel(), precision=4))
    print(f"Saved {out_dir / 'camera_intrinsics.yaml'} and camera_intrinsics.json")
    if result["rms"] > 1.0:
        print("Warning: RMS > 1 px. Check board dimensions, add more varied views, or drop blurry frames.")


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------


WRIST_CAMERA_GLOB = "/dev/v4l/by-id/*Innomaker*-video-index0"  # SO-101 wrist cam (Innomaker U20CAM)


def resolve_camera(source: str) -> int | str:
    """Turn 'wrist', an index, or a /dev path (incl. by-id symlinks) into something VideoCapture opens."""
    import glob
    import re

    if source == "wrist":
        matches = sorted(glob.glob(WRIST_CAMERA_GLOB))
        if not matches:
            raise RuntimeError(f"Wrist camera not found ({WRIST_CAMERA_GLOB}); pass --camera explicitly")
        source = matches[0]
    if source.isdigit():
        return int(source)
    m = re.fullmatch(r"/dev/video(\d+)", str(Path(source).resolve()))
    return int(m.group(1)) if m else source  # V4L2 backend opens by index, not by name


def open_camera(source: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    src = resolve_camera(source)
    print(f"Opening camera {source} -> {src}")
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {source}")
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Camera {source} opened but returned no frames")
    print(f"Camera {source}: {frame.shape[1]}x{frame.shape[0]}")
    return cap


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_board(args: argparse.Namespace) -> None:
    spec = board_from_args(args)
    board = spec.build()
    px_per_m = args.dpi / 0.0254
    size = (int(spec.squares_x * spec.square_length * px_per_m), int(spec.squares_y * spec.square_length * px_per_m))
    margin = int(0.01 * px_per_m)
    img = board.generateImage((size[0] + 2 * margin, size[1] + 2 * margin), marginSize=margin)
    cv2.imwrite(args.out, img)
    print(f"Wrote {args.out} ({img.shape[1]}x{img.shape[0]} px @ {args.dpi} dpi).")
    print("Print at 100% scale (no 'fit to page'), glue it flat, then MEASURE a square and pass --square-length.")


def cmd_calibrate(args: argparse.Namespace) -> None:
    spec = board_from_args(args)
    board = spec.build()
    detector = make_detector(board)
    samples, size = [], None
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        size = (img.shape[1], img.shape[0])
        corners, ids, _, _ = detect(detector, img)
        n = 0 if ids is None else len(ids)
        print(f"{path.name}: {n} corners")
        if n >= args.min_corners:
            samples.append((corners, ids))
    if size is None:
        sys.exit(f"No images found in {args.images}")
    result = calibrate(board, samples, size)
    save_calibration(result, size, spec, Path(args.out))


def cmd_capture(args: argparse.Namespace) -> None:
    img_dir = Path(args.out) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    pose_path = Path(args.pose)

    arm = None
    start_pose = None
    if not args.no_arm:
        arm = SO101Arm(args.port)
        start_pose = arm.read_positions()
        print(f"Start pose (raw ticks): {start_pose}")
        if pose_path.exists() and not args.teach:
            target = {k: int(v) for k, v in json.loads(pose_path.read_text())["raw_ticks"].items()}
            print(f"Moving to saved overhead pose from {pose_path} ...")
            arm.move_to(target, speed_ticks_per_s=args.speed)
            print("Arm locked.")
        else:
            arm.set_torque(False)
            print("TEACH mode: torque is OFF. Move the arm by hand so the camera looks down, then press L.")

    cap = open_camera(args.camera, args.width, args.height, args.fps)
    window = "SO-101 camera capture"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    existing = sorted(img_dir.glob("img_*.png"))
    next_idx = int(existing[-1].stem.split("_")[1]) + 1 if existing else 0
    saved = 0
    flash_until = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed")
                break

            view = frame.copy()
            if arm is None:
                arm_state = "ARM: disabled"
            elif arm.torque_on:
                arm_state = "ARM: LOCKED"
            else:
                arm_state = "ARM: FREE (teach) - press L to lock"
            lines = [arm_state, f"saved: {saved}  ->  {img_dir}", "L lock/unlock   SPACE save photo   Q quit"]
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
            if key == ord("l") and arm is not None:
                if arm.torque_on:
                    print("Unlocking: torque OFF - hold the arm!")
                    arm.set_torque(False)
                else:
                    pose = arm.hold_current()
                    pose_path.parent.mkdir(parents=True, exist_ok=True)
                    pose_path.write_text(json.dumps({"raw_ticks": pose}, indent=2))
                    print(f"Locked at {pose}; saved to {pose_path}")
            elif key == ord(" "):
                path = img_dir / f"img_{next_idx:03d}.png"
                cv2.imwrite(str(path), frame)  # raw frame, no overlay
                next_idx += 1
                saved += 1
                flash_until = time.time() + 0.2
                print(f"Saved {path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n{saved} photos saved in {img_dir}. Calibrate with:")
        print(f"  uv run {sys.argv[0]} calibrate --images {img_dir} --square-length <m> --marker-length <m>")
        if arm is not None:
            if arm.torque_on and start_pose is not None and not args.no_return:
                print("Returning arm to start pose ...")
                arm.move_to(start_pose, speed_ticks_per_s=args.speed)
            if not args.keep_torque:
                arm.set_torque(False)
                print("Torque released.")
            arm.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_board = sub.add_parser("board", help="Generate a printable ChArUco board PNG")
    add_board_args(p_board)
    p_board.add_argument("--out", default="charuco_board.png")
    p_board.add_argument("--dpi", type=int, default=300)
    p_board.set_defaults(func=cmd_board)

    p_cap = sub.add_parser("capture", help="Lock the arm overhead and save photos (SPACE)")
    p_cap.add_argument("--port", help="Follower arm serial port, e.g. /dev/ttyACM0")
    p_cap.add_argument("--no-arm", action="store_true", help="Only run the camera (arm already fixed)")
    p_cap.add_argument("--pose", default="src/camera_calib/wrist/so101_overhead_pose.json", help="Saved overhead pose file")
    p_cap.add_argument("--teach", action="store_true", help="Re-teach the pose even if the pose file exists")
    p_cap.add_argument("--speed", type=float, default=500.0, help="Max move speed in ticks/s (4096 ticks = 360 deg)")
    p_cap.add_argument("--no-return", action="store_true", help="Do not move back to the start pose on exit")
    p_cap.add_argument("--keep-torque", action="store_true", help="Leave torque on when the script exits")
    p_cap.add_argument(
        "--camera",
        default="wrist",
        help="'wrist' (auto-detect the Innomaker wrist cam), an index, or a device path such as /dev/video16",
    )
    p_cap.add_argument("--width", type=int, default=1280)
    p_cap.add_argument("--height", type=int, default=720)
    p_cap.add_argument("--fps", type=int, default=30)
    p_cap.add_argument("--out", default="src/camera_calib/wrist")
    p_cap.set_defaults(func=cmd_capture)

    p_cal = sub.add_parser("calibrate", help="Calibrate from a folder of saved images")
    add_board_args(p_cal)
    p_cal.add_argument("--images", required=True)
    p_cal.add_argument("--min-corners", type=int, default=12)
    p_cal.add_argument("--out", default="src/camera_calib/wrist")
    p_cal.set_defaults(func=cmd_calibrate)

    args = parser.parse_args()
    if args.command == "capture" and not args.no_arm and not args.port:
        parser.error("--port is required (or pass --no-arm)")
    args.func(args)


if __name__ == "__main__":
    main()
