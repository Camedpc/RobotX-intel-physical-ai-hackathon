"""Swap two Feetech motor IDs on one SO-101 arm, e.g. when two motors were mounted in each other's joints.

Usage: python swap_ids.py <port> <id_a> <id_b>
Use `arm.sh monitor` first to confirm which motor sits in which joint. Recalibrate the arm afterwards.
"""

import sys
import warnings

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

warnings.filterwarnings("ignore")
port, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
TEMP_ID = 20  # unused on an SO-101 bus (IDs 1-6)

motors = {f"id{i}": Motor(i, "sts3215", MotorNormMode.RANGE_M100_100) for i in (a, b)}
bus = SerialMotorsBus(port, motors)
bus.connect(handshake=False)
bus.disable_torque()

missing = [i for i in (a, b) if bus.ping(f"id{i}") is None]
if missing:
    sys.exit(f"Motor ID(s) {missing} did not answer on {port}. Nothing changed.")

if input(f"Swap motor IDs {a} <-> {b} on {port}? Type yes: ").strip().lower() != "yes":
    sys.exit("Nothing changed.")

hw = bus._connected_bus  # lerobot 0.7 exposes no public change-id call outside setup_motors
d = bus._definition(f"id{a}")
hw.change_id(d, a, TEMP_ID)
hw.change_id(d, b, a)
hw.change_id(d, TEMP_ID, b)

ok = all(bus.ping(f"id{i}") is not None for i in (a, b))
print(f"Swapped {a} <-> {b}: {'both answer' if ok else 'CHECK WIRING, a motor did not answer'}.")
print("Now recalibrate this arm: ./arm.sh calibrate <role>")
