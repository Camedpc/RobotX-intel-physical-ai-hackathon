import sys, numpy as np, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
from park import REST, REF, park, way
arm = Arm(); xy = np.array([float(sys.argv[1]), float(sys.argv[2])]) / 1000; roll = np.radians(float(sys.argv[3]))
qv, e, _ = ik_axis(np.r_[0.15, -0.181, 0.012], 0.20, 11.6, [REST, REF]); arm.move(qv, 40.0, lag=230); arm.move({**qv, "wrist_roll": roll}, 40.0, lag=230)
for d in (0.16, 0.135):
    q, e, t = ik_axis(np.r_[xy, 0.012], d, 0.0, [arm.q(), REF], roll=roll); print(f"d {d}: ik err {e:.1f} tilt {t:.1f}; way trunk/tip {way(arm.q(), q)}")
    arm.move(q, 30.0, settle=1.5, lag=230); time.sleep(0.5); r = arm.read(); qr = arm.q()
    print("  cmd-read ticks", {j: kin.rad_to_ticks(j, q[j]) - r[j] for j in JOINTS}, f"tilt read {tilt_of(qr):.1f}, wrist z cmd {geom(q)[0][2]*1000:.0f} read {geom(qr)[0][2]*1000:.0f}")
    print("  load", [arm.pk.read2ByteTxRx(arm.ph, i, 60)[0] for i in range(1, 6)], "units", {j: round(ticks_to_units(j, r[j]), 1) for j in JOINTS})
park(arm, 40.0, lambda *a: None)
