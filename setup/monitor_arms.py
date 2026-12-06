"""Live raw positions of every motor on both SO-101 arms (torque off). Ctrl+C to quit.

Usage: python monitor_arms.py /dev/ttyACM0 /dev/ttyACM1
"""
import sys
import time
import warnings

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

warnings.filterwarnings("ignore")
names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ports = {"follower": sys.argv[1], "leader": sys.argv[2]}
buses = {}
for role, port in ports.items():
    m = {n: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100) for i, n in enumerate(names)}
    b = SerialMotorsBus(port, m)
    b.connect(handshake=False)
    b.disable_torque()
    buses[role] = b

start = {}
try:
    while True:
        lines = [f"{'joint (id)':<20}{'FOLLOWER':>10}{'moved':>8}   {'LEADER':>10}{'moved':>8}"]
        for i, n in enumerate(names):
            row = f"{n + f' ({i + 1})':<20}"
            for role, b in buses.items():
                try:
                    v = b.read("Present_Position", n, normalize=False)
                    start.setdefault((role, n), v)
                    row += f"{v:>10}{abs(v - start[(role, n)]):>8}   "
                except Exception:
                    row += f"{'NO REPLY':>10}{'':>8}   "
            lines.append(row)
        print("\033[H\033[J" + "\n".join(lines) + "\n\nMove ONE joint at a time; watch which row's 'moved' grows. Ctrl+C to quit.")
        time.sleep(0.2)
except KeyboardInterrupt:
    pass
