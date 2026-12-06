"""Read-only: positions and stored offsets/limits of the six motors on each port. Nothing is written."""
import sys, json
import scservo_sdk as scs
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
def sm(v, bit):  # sign-magnitude
    return -(v & ((1 << bit) - 1)) if v & (1 << bit) else v
for port in sys.argv[1:]:
    ph = scs.PortHandler(port); pk = scs.PacketHandler(0)
    if not ph.openPort() or not ph.setBaudRate(1_000_000):
        print(port, "cannot open"); continue
    print("==", port)
    for i, n in enumerate(NAMES, 1):
        pos, r1, _ = pk.read2ByteTxRx(ph, i, 56)
        off, r2, _ = pk.read2ByteTxRx(ph, i, 31)
        lo, _, _ = pk.read2ByteTxRx(ph, i, 9); hi, _, _ = pk.read2ByteTxRx(ph, i, 11)
        tq, _, _ = pk.read1ByteTxRx(ph, i, 40); volt, _, _ = pk.read1ByteTxRx(ph, i, 62); temp, _, _ = pk.read1ByteTxRx(ph, i, 63)
        print(f"  {i} {n:14s} pos {pos:5d} offset {sm(off, 11):6d} limits {lo}-{hi} torque {tq} {volt/10:.1f} V {temp} C  comm {r1}")
    ph.closePort()
