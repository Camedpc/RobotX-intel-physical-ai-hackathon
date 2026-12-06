"""Start the orchestrator and its web page.

    uv run run.py                 real arm, Studio policies            (config.toml)
    uv run run.py --mode sim      MuJoCo scan + real anomaly model, policies are timers, no arm
    uv run run.py --mode mock     drawn frames and made-up scores, for the UI
    uv run run.py --mode mock --once     one cycle in the terminal, no web page

Then open http://127.0.0.1:8770
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pipeline import Pipeline  # noqa: E402


def merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(paths: list[Path]) -> dict:
    cfg: dict = {}
    for p in paths:
        cfg = merge(cfg, tomllib.loads(p.read_text()))
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["real", "sim", "mock"], default="real")
    ap.add_argument("--config", action="append", type=Path, help="extra TOML file(s) laid over config.toml")
    ap.add_argument("--runs", type=Path, default=HERE / "runs", help="where scan frames, heat maps and logs go")
    ap.add_argument("--port", type=int)
    ap.add_argument("--host")
    ap.add_argument("--prompt")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--once", action="store_true", help="run one cycle now and exit (no web page)")
    ap.add_argument("--mock-speed", type=float, default=1.0)
    ap.add_argument("--mock-fail-rate", type=float, default=0.0)
    ap.add_argument("--mock-seed", type=int)
    args = ap.parse_args()

    files = [HERE / "config.toml"] + ([HERE / "config.sim.toml"] if args.mode == "sim" else []) + (args.config or [])
    cfg = load_config(files)
    op, dec = cfg.get("operator", {}), cfg.get("decision", {})

    if args.mode == "mock":
        from blocks_mock import MockBlocks

        blocks = MockBlocks(args.mock_speed, args.mock_seed, args.mock_fail_rate)
        threshold, score_max = 0.5, 1.0
    else:
        from blocks_real import RealBlocks

        blocks = RealBlocks(cfg)
        threshold, score_max = dec.get("threshold", 0.58), dec.get("score_max", 1.0)

    pipe = Pipeline(blocks, args.runs, threshold=args.threshold if args.threshold is not None else threshold, score_max=score_max,
                    prompt=args.prompt or op.get("prompt", "sort anomalies in red plate"),
                    use_next_cube=op.get("use_next_cube", False) or args.mode == "mock", loop=op.get("loop", False))

    if args.once:
        seen = 0

        def show(snap: dict) -> None:
            nonlocal seen
            for entry in snap["log"][seen:]:
                print(f"[{entry['level']:6}] {entry['stage'] or '-':9} {entry['msg']}")
            seen = len(snap["log"])

        pipe.subscribe(show)
        pipe.start()
        try:
            pipe.join()
        except KeyboardInterrupt:
            pipe.stop()
            pipe.join(15)
        snap = pipe.snapshot()
        print({"verdict": snap["verdict"], "instruction": snap["instruction"], "error": snap["error"],
               "stages": {s["id"]: s["status"] for s in snap["stages"]}})
        getattr(blocks, "close", lambda: None)()
        sys.exit(0 if not snap["error"] and snap["verdict"] else 1)

    from server import make_server

    host, port = args.host or cfg["server"]["host"], args.port or cfg["server"]["port"]
    srv = make_server(pipe, host, port)
    print(f"RobotX orchestrator ({blocks.name}) -> http://{host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping ...")
        pipe.stop()
        pipe.join(15)
    finally:
        getattr(blocks, "close", lambda: None)()


if __name__ == "__main__":
    main()
