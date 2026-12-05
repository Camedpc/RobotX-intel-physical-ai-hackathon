"""Replay a live recording through the tracker and print every id event.

  python scripts/replay_recording.py recordings/rec_20261205_025415            # or any of its files
  python scripts/replay_recording.py recordings/rec_20261205_025415 --events-only

Uses the stored settings, calibration frame, depth frames and timestamps, so the tracker sees what it
saw live. Prints NEW / state-change / FORGOT events and the moments where the replay disagrees with the
tracks logged live (expected after a tracker change: that is how you see what the change did).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from perception.app.replay import replay


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path, help="rec_<time> stem, or any file of the recording")
    ap.add_argument("--events-only", action="store_true", help="do not list the live-vs-replay differences")
    ap.add_argument("--max-diffs", type=int, default=40)
    args = ap.parse_args()
    res = replay(args.recording, on_event=print)
    print(f"\n{res.updates} tracker updates replayed, {len(res.differences)} differ from the live log")
    if not args.events_only:
        for line in res.differences[: args.max_diffs]:
            print("  ", line)
        if len(res.differences) > args.max_diffs:
            print(f"   ... {len(res.differences) - args.max_diffs} more")


if __name__ == "__main__":
    main()
