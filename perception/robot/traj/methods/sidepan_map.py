"""Reachability map for methods/sidepan.py: for one brick place, the lowest camera (elevation above the table, seen
from the brick) that the model allows on each side of the brick, the roll axis being allowed anywhere, with the brick
in view clear of the fingers and everything safe (harness rules, plus this method's two own rules, sidepan_lib.guard
and sidepan_lib.real, unless guard=False).   python sidepan_map.py R_MM BEARING_DEG [STEP_DEG]   prints the map twice:
harness rules only, then with the two own rules and margins (10 px, 6 mm)."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import JOINTS, R0, R1, brick, kin
import sidepan_lib as sl


def build(xy, step=6.0, pan_step=4.0, roll_step=10.0, m_px=0.0, m_mm=0.0, pan_span=70.0, guard=True):
    p = brick(xy); b = np.arctan2(xy[1], xy[0]); g = lambda j: np.arange(kin.lo[j] + 0.03, kin.hi[j] - 0.03, np.radians(step))
    A, B, C = np.meshgrid(g("shoulder_lift"), g("elbow_flex"), g("wrist_flex"), indexing="ij"); P3 = np.c_[A.ravel(), B.ravel(), C.ravel()]
    T = sl.fk(np.c_[np.zeros(len(P3)), P3, np.zeros(len(P3))]); P3 = P3[(T[:, 2, 3] >= 0.05) & (T[:, 2, 3] <= 0.30)]
    pans = b + np.radians(np.arange(-pan_span, pan_span + 0.1, pan_step)); rolls = np.arange(R0, R1 + 1e-6, np.radians(roll_step)); out = []
    for pan in pans:
        Tw = sl.fk(np.c_[np.full(len(P3), pan), P3, np.zeros(len(P3))]); near = np.linalg.norm(Tw[:, :3, 3] - p, axis=1) < 0.30; S = P3[near]
        if not len(S): continue
        Q = np.c_[np.full(len(S) * len(rolls), pan), np.repeat(S, len(rolls), axis=0), np.tile(rolls, len(S))]; L = sl.look(Q, p); safe, seen = sl.good(L, m_px, m_mm); k = (safe & seen & sl.guard(Q, L, m_mm) & sl.real(L, 4 * m_mm)) if guard else (safe & seen)
        out.append(np.c_[Q[k], L["az"][k], L["el"][k], L["px"][k]])
    return np.concatenate(out)          # columns: 5 joints, az, el, px x, px y


if __name__ == "__main__":
    r, bd = float(sys.argv[1]) / 1000, float(sys.argv[2]); step = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
    xy = (r * np.cos(np.radians(bd)), r * np.sin(np.radians(bd))); t0 = time.time()
    for m_px, m_mm, gd in ((0, 0, False), (10, 0.006, True)):
        M = build(xy, step, m_px=m_px, m_mm=m_mm, guard=gd); p = brick(xy)
        print(f"brick {r*1000:.0f} mm at {bd:+.0f} deg | {'own rules too' if gd else 'harness rules only'} | margins +{m_px} px +{m_mm*1000:.0f} mm | {len(M)} good poses ({time.time()-t0:.0f} s)")
        print(" side  | lowest el | pan-brg lift elbow flex roll | px        | axis passes mm from brick | lean deg")
        for a in range(-180, 180, 15):
            k = (M[:, 5] >= a) & (M[:, 5] < a + 15)
            if not k.any(): print(f"{a:+5d}  | none"); continue
            m = M[k][np.argmin(M[k][:, 6])]; T = sl.fk(m[None, :5])[0]; o, ax = T[:3, 3], -T[:3, 2]; off = np.linalg.norm(np.cross(p - o, ax))
            print(f"{a:+5d}  | {m[6]:5.1f}     | {np.degrees(m[0]) - bd:+5.0f} {np.degrees(m[1]):+5.0f} {np.degrees(m[2]):+5.0f} {np.degrees(m[3]):+5.0f} {np.degrees(m[4]):+5.0f} | {m[7]:4.0f} {m[8]:4.0f} | {off*1000:5.0f} | {np.degrees(np.arccos(-ax[2])):4.0f}")
    np.save(Path(sys.argv[4]) if len(sys.argv) > 4 else Path(__file__).with_name("sidepan_map_last.npy"), M)
