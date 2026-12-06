"""The inspection cycle as a state machine. It knows the order of the steps, not how they are done.

    SCAN A -> DETECT A -> FLIP -> SCAN B -> DETECT B -> DECIDE -> SORT -> (NEXT CUBE) -> idle or again

"How" lives in a Blocks object (blocks_real.py for the arm, blocks_mock.py for a demo without it). Every
change is written to one JSON-able state dict and pushed to listeners, which is all the UI reads.
"""

from __future__ import annotations

import copy
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from routing import Routing, parse_prompt

STAGES = [
    ("scan_a", "Scan", "360° scan, top side"),
    ("detect_a", "Detect", "Anomalib on the scan"),
    ("flip", "Flip", "Pi0.5 flips the cube"),
    ("scan_b", "Scan", "360° scan, other side"),
    ("detect_b", "Detect", "Anomalib on the scan"),
    ("decide", "Decide", "Score against the threshold"),
    ("sort", "Sort", "Pi0.5 puts the cube away"),
    ("next", "Next cube", "Pick from the unsorted plate"),
]


class Stopped(Exception):
    """The operator pressed Stop."""


class BlockError(Exception):
    """A step failed; the cycle ends and the arm is left as the block left it."""


@dataclass
class ScanResult:
    frames: list[Path]
    info: dict = field(default_factory=dict)


@dataclass
class FrameScore:
    frame: str  # image path under the runs folder (Context.rel)
    score: float  # 0..1, higher = more anomalous
    overlay: str | None = None  # heat-map image, same convention
    used: bool = True  # False: no cube found in this frame, not counted


@dataclass
class Detection:
    frames: list[FrameScore]
    score: float  # aggregated over the frames
    info: dict = field(default_factory=dict)


class Blocks(Protocol):
    """What the pipeline needs from the outside world. Every call blocks until the step is over.

    `ctx.check()` must be called regularly inside long steps: it raises Stopped when the operator stops.
    """

    name: str

    def describe(self) -> dict: ...  # shown in the UI: devices, models, thresholds
    def scan(self, ctx: "Context", side: str) -> ScanResult: ...
    def detect(self, ctx: "Context", side: str, scan: ScanResult) -> Detection: ...
    def flip(self, ctx: "Context") -> dict: ...
    def sort(self, ctx: "Context", instruction: str, plate: str) -> dict: ...
    def next_cube(self, ctx: "Context") -> bool: ...  # True: a new cube is on the inspection zone
    def go_idle(self, ctx: "Context") -> None: ...
    def emergency_stop(self) -> None: ...  # from another thread: stop whatever is moving


class Context:
    """Handed to the blocks: where to write files, how to report progress, when to stop."""

    def __init__(self, pipe: "Pipeline", cycle_dir: Path) -> None:
        self._pipe, self.dir = pipe, cycle_dir

    def rel(self, path: Path) -> str:
        """Path as the UI can fetch it (under /runs/)."""
        return str(Path(path).resolve().relative_to(self._pipe.runs_dir.resolve()))

    def check(self) -> None:
        if self._pipe._stop.is_set():
            raise Stopped

    def sleep(self, seconds: float) -> None:
        if self._pipe._stop.wait(seconds):
            raise Stopped

    def log(self, msg: str, level: str = "info") -> None:
        self._pipe.log(msg, level)

    def progress(self, stage: str, **detail) -> None:
        """Live detail for the running step (shown under it and in the side panels)."""
        self._pipe._update_stage(stage, **detail)

    def publish(self, **patch) -> None:
        """Top-level state the UI shows: live (camera views), policy (telemetry)."""
        self._pipe._patch(**patch)


def decide(score_a: float, score_b: float | None, threshold: float) -> dict:
    """A cube is defective if EITHER side scores above the threshold: a defect shows on one side only."""
    scores = [s for s in (score_a, score_b) if s is not None]
    worst = max(scores)
    side = "top" if worst == score_a else "flipped"
    defective = worst >= threshold
    return {
        "defective": defective,
        "score": worst,
        "threshold": threshold,
        "margin": worst - threshold,
        "side": side,
        "reason": (f"{side} side scores {worst:.2f}, at or above {threshold:.2f}" if defective
                   else f"both sides below {threshold:.2f} (highest {worst:.2f}, {side} side)"),
    }


class Pipeline:
    def __init__(self, blocks: Blocks, runs_dir: Path, *, threshold: float = 0.5, score_max: float = 1.0,
                 prompt: str = "sort anomalies in red plate",
                 use_next_cube: bool = False, loop: bool = False) -> None:
        self.blocks, self.runs_dir = blocks, Path(runs_dir)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._listeners: list[Callable[[dict], None]] = []
        self._routing = parse_prompt(prompt)
        self._session = self.runs_dir / time.strftime("%Y%m%d_%H%M%S")  # one folder per launch, one sub-folder per cube
        self.state: dict = {
            "mode": blocks.name,
            "blocks": blocks.describe(),
            "running": False,
            "stopping": False,
            "cycle": 0,
            "cycle_started": None,
            "stage": None,
            "stages": self._fresh_stages(use_next_cube),
            "prompt": prompt,
            "routing": self._routing.as_dict(),
            "threshold": threshold,
            "score_max": score_max,  # right end of the score gauge; scores are raw model output
            "options": {"use_next_cube": use_next_cube, "loop": loop},
            "scans": {},
            "verdict": None,
            "instruction": None,
            "plate": None,
            "policy": None,
            "live": None,
            "stats": {"cycles": 0, "good": 0, "defective": 0, "failed": 0, "cycle_s": [], "history": []},
            "log": [],
            "error": None,
        }

    # ---- state plumbing ------------------------------------------------------------------------------------

    @staticmethod
    def _fresh_stages(use_next: bool) -> list[dict]:
        return [{"id": i, "label": l, "hint": h, "status": "skipped" if i == "next" and not use_next else "pending",
                 "started": None, "ended": None, "detail": {}} for i, l, h in STAGES]

    def subscribe(self, fn: Callable[[dict], None]) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(fn)
        return lambda: self._listeners.remove(fn) if fn in self._listeners else None

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self.state)

    def _emit(self) -> None:
        snap = self.snapshot()
        for fn in list(self._listeners):
            try:
                fn(snap)
            except Exception:  # a dead browser tab must not stop the arm
                pass

    def _patch(self, **patch) -> None:
        with self._lock:
            self.state.update(patch)
        self._emit()

    def _stage(self, stage_id: str) -> dict:
        return next(s for s in self.state["stages"] if s["id"] == stage_id)

    def _update_stage(self, stage_id: str, **detail) -> None:
        with self._lock:
            self._stage(stage_id)["detail"].update(detail)
        self._emit()

    def log(self, msg: str, level: str = "info") -> None:
        with self._lock:
            self.state["log"].append({"t": time.time(), "level": level, "stage": self.state["stage"], "msg": msg})
            del self.state["log"][:-300]
        self._emit()

    # ---- operator commands ---------------------------------------------------------------------------------

    def set_prompt(self, prompt: str) -> dict:
        with self._lock:
            self._routing = parse_prompt(prompt)
            self.state.update(prompt=prompt, routing=self._routing.as_dict())
        self.log(f'Prompt "{prompt}" -> defective: {self._routing.defective} plate, good: {self._routing.good} plate'
                 + ("" if self._routing.understood else " (not understood, default used)"),
                 "info" if self._routing.understood else "warn")
        return self._routing.as_dict()

    def set_threshold(self, threshold: float) -> None:
        self._patch(threshold=max(0.0, float(threshold)))

    def set_options(self, **options) -> None:
        with self._lock:
            self.state["options"].update({k: bool(v) for k, v in options.items() if k in self.state["options"]})
            if not self.state["running"]:
                self.state["stages"] = self._fresh_stages(self.state["options"]["use_next_cube"])
        self._emit()

    def start(self) -> bool:
        with self._lock:
            if self.state["running"]:
                return False
            self._stop.clear()
            self.state.update(running=True, stopping=False, error=None)
            self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
            self._thread.start()
        self._emit()
        return True

    def stop(self) -> None:
        """Stop now: flag the loop and tell the blocks to halt whatever is moving."""
        if not self.state["running"]:
            return
        self._patch(stopping=True)
        self._stop.set()
        self.log("Stop requested", "warn")
        try:
            self.blocks.emergency_stop()
        except Exception as e:
            self.log(f"emergency_stop failed: {e}", "error")

    def join(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    # ---- the cycle -----------------------------------------------------------------------------------------

    def _run(self) -> None:
        try:
            while True:
                again = self._cycle()
                if not again or self._stop.is_set():
                    break
        finally:
            with self._lock:
                self.state.update(running=False, stopping=False, stage=None, policy=None)
            self._emit()

    def _do(self, ctx: Context, stage_id: str, fn: Callable[[], dict | None]) -> None:
        ctx.check()
        with self._lock:
            st = self._stage(stage_id)
            st.update(status="running", started=time.time(), ended=None, detail={})
            self.state["stage"] = stage_id
        self._emit()
        try:
            detail = fn() or {}
        except Stopped:
            self._end_stage(stage_id, "stopped")
            raise
        except Exception as e:
            self._end_stage(stage_id, "failed", error=str(e))
            raise
        self._end_stage(stage_id, "done", **detail)

    def _end_stage(self, stage_id: str, status: str, **detail) -> None:
        with self._lock:
            st = self._stage(stage_id)
            st.update(status=status, ended=time.time())
            st["detail"].update(detail)
        self._emit()

    def _cycle(self) -> bool:
        """One cube. Returns True if another cube is waiting and the loop should go on."""
        with self._lock:
            n = self.state["cycle"] + 1
            opts = dict(self.state["options"])
            cycle_dir = self._session / f"cycle_{n:03d}"
            cycle_dir.mkdir(parents=True, exist_ok=True)
            self.state.update(cycle=n, cycle_started=time.time(), stages=self._fresh_stages(opts["use_next_cube"]), scans={},
                              verdict=None, instruction=None, plate=None, policy=None, error=None,
                              cycle_dir=str(cycle_dir.relative_to(self.runs_dir)))
        ctx = Context(self, cycle_dir)
        self.log(f"Cycle {n}: cube expected on the inspection zone")
        t0, verdict, more = time.time(), None, False
        scans: dict[str, ScanResult] = {}
        dets: dict[str, Detection] = {}
        try:
            for side, scan_id, det_id in (("a", "scan_a", "detect_a"), ("b", "scan_b", "detect_b")):
                if side == "b":
                    self._do(ctx, "flip", lambda: self.blocks.flip(ctx))

                def scan(side=side, scan_id=scan_id):
                    scans[side] = self.blocks.scan(ctx, side)
                    names = [ctx.rel(p) for p in scans[side].frames]
                    self._set_scan(side, frames=[{"frame": f, "score": None, "overlay": None, "used": True} for f in names])
                    return {"frames": len(names), **scans[side].info}

                def detect(side=side):
                    dets[side] = d = self.blocks.detect(ctx, side, scans[side])
                    self._set_scan(side, frames=[vars(f) for f in d.frames], score=d.score, info=d.info)
                    return {"score": d.score, "frames_used": sum(f.used for f in d.frames)}

                self._do(ctx, scan_id, scan)
                self._do(ctx, det_id, detect)

            def judge():
                nonlocal verdict
                verdict = decide(dets["a"].score, dets["b"].score, self.state["threshold"])
                routing = self._routing
                plate, instruction = routing.plate_for(verdict["defective"]), routing.instruction_for(verdict["defective"])
                self._patch(verdict=verdict, plate=plate, instruction=instruction)
                self.log(f"Verdict: {'DEFECTIVE' if verdict['defective'] else 'GOOD'} ({verdict['reason']}) -> {plate} plate",
                         "warn" if verdict["defective"] else "ok")
                return {"defective": verdict["defective"], "score": verdict["score"], "plate": plate}

            self._do(ctx, "decide", judge)
            self._do(ctx, "sort", lambda: self.blocks.sort(ctx, self.state["instruction"], self.state["plate"]))

            if opts["use_next_cube"]:
                def nxt():
                    nonlocal more
                    more = bool(self.blocks.next_cube(ctx))
                    return {"cube_ready": more}
                self._do(ctx, "next", nxt)
            self._finish(n, t0, verdict, None)
        except Stopped:
            self.log("Stopped by the operator: the arm holds where it is", "warn")
            self._finish(n, t0, verdict, "stopped")
            return False
        except Exception as e:
            self.log(f"{type(e).__name__}: {e}", "error")
            if not isinstance(e, BlockError):
                self.log(traceback.format_exc(limit=4), "error")
            self._patch(error=str(e))
            self._finish(n, t0, verdict, "failed")
            return False

        if more and opts["use_next_cube"] and self.state["options"]["loop"]:
            return True
        try:
            self.blocks.go_idle(ctx)
            self.log("Arm back at the idle pose")
        except Stopped:
            pass
        except Exception as e:
            self.log(f"Could not return to idle: {e}", "error")
        return False

    def _set_scan(self, side: str, **patch) -> None:
        with self._lock:
            self.state["scans"].setdefault(side, {"frames": [], "score": None, "info": {}}).update(patch)
        self._emit()

    def _finish(self, n: int, t0: float, verdict: dict | None, problem: str | None) -> None:
        dt = time.time() - t0
        with self._lock:
            s = self.state["stats"]
            s["cycles"] += 1
            outcome = problem or ("defective" if verdict and verdict["defective"] else "good")
            if problem:
                s["failed"] += 1
            else:
                s[outcome] += 1
                s["cycle_s"].append(round(dt, 1))
            s["history"].append({"cycle": n, "outcome": outcome, "score": verdict and verdict["score"], "plate": self.state["plate"],
                                 "seconds": round(dt, 1), "at": time.time()})
            del s["history"][:-50]
        self._emit()
