"""Reliability numbers for a recording (dropouts, detection rate, id churn, flapping), optionally against a baseline.

  python scripts/eval_recording.py recordings/rec_20261205_043242
  python scripts/eval_recording.py recordings/rec_... --baseline dark_known=false,fill_holes=false
  python scripts/eval_recording.py recordings/rec_... --set min_value=50 --limit 60

--set / --baseline take detector settings (name=value, comma separated). See perception/app/evaluate.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from perception.app.evaluate import evaluate, parse_overrides, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--set", help="detector settings for the main run, e.g. min_value=50")
    ap.add_argument("--baseline", help="also run with these detector settings and print both side by side")
    ap.add_argument("--limit", type=float, help="only the first N seconds of the recording")
    ap.add_argument("--no-adapt", action="store_true", help="do not re-centre the colours on the bricks at calibration")
    ap.add_argument("--stored", action="store_true", help="use the settings stored in the recording, not today's defaults")
    args = ap.parse_args()
    results = {}
    if args.baseline:
        results["baseline"] = evaluate(args.recording, parse_overrides(args.baseline), limit_s=args.limit, stored=args.stored,
                                       adapt=not args.no_adapt)
    results["current"] = evaluate(args.recording, parse_overrides(args.set), limit_s=args.limit, stored=args.stored,
                                  adapt=not args.no_adapt)
    print(report(results))


if __name__ == "__main__":
    main()
