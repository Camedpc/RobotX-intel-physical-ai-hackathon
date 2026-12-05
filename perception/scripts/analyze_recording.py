"""Print a one-page report on a live recording (timing, ids, per-track history, decisions, flags).

  python scripts/analyze_recording.py recordings/rec_20261205_025415        # or any file of the recording

Reads only the track log, so it is instant. The FLAGS section lists what to look at in the videos
(late id births, oversized or short-lived tracks, jumps, flapping, bowls out of sight).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from perception.app.analysis import analyze


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--settle", type=float, default=3.0, help="ids born after this many seconds are flagged")
    ap.add_argument("--jump", type=float, default=120.0, help="flag centroid moves bigger than this many px per update")
    args = ap.parse_args()
    print(analyze(args.recording, settle_s=args.settle, jump_px=args.jump))


if __name__ == "__main__":
    main()
