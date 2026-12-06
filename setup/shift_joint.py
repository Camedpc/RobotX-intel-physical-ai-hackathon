"""Shift one joint's zero (homing offset) on an SO-101 arm, on the motor and in the lerobot calibration file.

Use when a joint is calibrated a fixed angle off, e.g. wrist_roll a quarter turn off in Studio's 3D view.
4096 steps = 360 degrees, so 90 degrees = 1024 steps. Positive steps shift the joint's reading one way,
negative the other: try one sign, check Studio's 3D view, and undo with the opposite sign if needed.

Usage: python shift_joint.py <port> <calibration.json> <joint> <steps>
"""

import json
import sys
import warnings

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

warnings.filterwarnings("ignore")
port, calib_path, joint, steps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
if joint not in names:
    sys.exit(f"joint must be one of {names}")

motors = {n: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100) for i, n in enumerate(names)}
bus = SerialMotorsBus(port, motors)
bus.connect(handshake=False)
bus.disable_torque()

calib = bus.read_calibration()
old = calib[joint].homing_offset
new = old + steps
if not -2047 <= new <= 2047:  # STS3215 homing offset is an 11-bit sign-magnitude value
    new = (new + 2048) % 4096 - 2048
    new = max(-2047, min(2047, new))
calib[joint] = MotorCalibration(**{**calib[joint].__dict__, "homing_offset": new})
bus.write_calibration(calib, cache=False)
check = bus.read_calibration()[joint].homing_offset
print(f"{joint} homing offset: {old} -> {check} (motor)")

with open(calib_path) as f:
    data = json.load(f)
data[joint]["homing_offset"] = check
with open(calib_path, "w") as f:
    json.dump(data, f, indent=4)
print(f"updated {calib_path}")
bus._connected_bus.close()
