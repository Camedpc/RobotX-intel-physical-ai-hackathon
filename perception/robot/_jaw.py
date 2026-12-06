import sys, cv2, numpy as np, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
arm = Arm(); cap = open_camera(); q = arm.q(); T = cam_pose(q); Tg = kin.chain.fk(q)
for g in [int(x) for x in sys.argv[2:]]:
    arm.gripper(g); time.sleep(1.2)
    for _ in range(6): ok, f = cap.read()
    load, _, _ = arm.pk.read2ByteTxRx(arm.ph, 6, 60); print("gripper cmd", g, "read", arm.read()["gripper"], "load", load)
    for x in (0.0, 0.012, 0.024, 0.036, -0.012):
        for z, col in ((-0.098, (0, 0, 255)), (-0.075, (0, 255, 255))):
            p = (Tg @ np.r_[x, 0, z, 1])[:3]; px = to_pixel(T, p)
            if px is not None: cv2.circle(f, tuple(int(v) for v in px), 4, col, -1); cv2.putText(f, f"{x*1000:.0f}", tuple(int(v) for v in px + (5, -5)), 0, 0.4, col, 1)
    cv2.imwrite(str(out / f"jaw_{g}.jpg"), f)
print("gripper x axis in base:", np.round(Tg[:3, 0], 2), "y:", np.round(Tg[:3, 1], 2), " T_GC cam pos in gripper:", np.round(T_GC[:3, 3] * 1000))
cap.release()
