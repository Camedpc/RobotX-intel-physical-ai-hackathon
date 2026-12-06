import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
from park import REST, REF
for xy in ((0.120, -0.226), (0.121, -0.174), (0.174, -0.230), (0.233, -0.007)):
    for d in (0.135, 0.10):
        q, e, t = ik_axis(np.r_[xy, 0.012], d, 0.0, [REST, REF], roll=0.0)
        print(xy, d, f"err {e:.1f} mm tilt {t:.1f}", {j: round(ticks_to_units(j, kin.rad_to_ticks(j, q[j])), 1) for j in JOINTS[:4]})
print("limits units", {j: (round(ticks_to_units(j, kin.rad_to_ticks(j, kin.lo[j])), 1), round(ticks_to_units(j, kin.rad_to_ticks(j, kin.hi[j])), 1)) for j in JOINTS})
