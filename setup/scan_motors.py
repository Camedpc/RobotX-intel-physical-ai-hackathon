"""Ping SO-101 motor IDs 1-6 (and the factory default ID 1 alone) at common baudrates."""
import sys
import warnings

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

warnings.filterwarnings("ignore")
port = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM0"
names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
motors = {n: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100) for i, n in enumerate(names)}

bus = SerialMotorsBus(port, motors)
bus.connect(handshake=False)
print("\n=== SCAN RESULT ===")
any_found = False
for baud in (1_000_000, 500_000, 115_200, 57_600):
    bus.set_baudrate(baud)
    found = [n for n in names if bus.ping(n, num_retry=1) is not None]
    if found:
        any_found = True
        print(f"baudrate {baud}: {', '.join(f'{n}(id {motors[n].id})' for n in found)}")
        if baud == SerialMotorsBus.default_baudrate:
            volts = [bus.read("Present_Voltage", n, normalize=False) / 10 for n in found]
            limits = [bus.read("Max_Voltage_Limit", n, normalize=False) / 10 for n in found]
            print(f"supply now: {min(volts)}-{max(volts)} V | motor max-voltage limits: {sorted(set(limits))} V")
            if max(limits) <= 8.5:
                print("-> 7.4 V motors: use the 5 V supply. 12 V would exceed their limit.")
            else:
                print("-> Some limits are above 8 V; the register alone doesn't prove 12 V motors (leader gear"
                      " motors report 12 V). Check the motor stickers before ever using a 12 V supply.")
bus.set_baudrate(SerialMotorsBus.default_baudrate)
try:
    bus.disconnect()
except ConnectionError:
    pass
if not any_found:
    print("No motors responded. Check motor power (USB only powers the board) and the board-to-motor cable.")
print("Fully configured SO-101 = all 6 found at baudrate 1000000.")
print("Only id 1 found = motors are factory default (all id 1) -> run motor setup.")
