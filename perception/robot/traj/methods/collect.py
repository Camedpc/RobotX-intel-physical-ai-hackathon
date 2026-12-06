"""collect: the path used to record the dataset. It is leanroll (one continuous turn, the roll axis always through the
brick, the wrist leaning away from the base then towards it) with the wrist 150 mm from the brick instead of 135.
The fingertips sit on the roll axis, so they stay at the same distance from the brick whatever the lean: 64 mm from its
centre here. That leaves room for a brick lying on its side (32 mm tall), which leanlaw does not (8 mm in the model).
Cost: the camera is further and higher, walls are seen at 25 degrees at worst and 36 median instead of 27 and 41."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import leanroll


def plan(xy):
    old, lens = leanroll.DIST, leanroll.M["lens"]; leanroll.DIST = 0.150; leanroll.M["lens"] = leanroll.LENS_MIN + 0.014      # the real arm came 5 mm closer to the base than planned
    try: return leanroll.plan(xy)
    finally: leanroll.DIST = old; leanroll.M["lens"] = lens
