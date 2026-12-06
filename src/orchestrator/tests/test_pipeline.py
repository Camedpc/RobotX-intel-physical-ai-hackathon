import json
import math

import pytest

from pipeline import BlockError, Detection, FrameScore, Pipeline, ScanResult, decide
from server import dumps


class FakeBlocks:
    """Scores are scripted per side; every call is recorded in order."""

    name = "fake"

    def __init__(self, scores, fail=None, cubes=0, hang=None):
        self.scores, self.fail, self.cubes, self.hang, self.calls = scores, fail, cubes, hang, []

    def describe(self):
        return {}

    def _step(self, ctx, name):
        self.calls.append(name)
        if self.fail == name:
            raise BlockError(f"{name} broke")
        if self.hang == name:
            ctx.sleep(30)

    def scan(self, ctx, side):
        self._step(ctx, f"scan_{side}")
        frame = ctx.dir / f"{side}.png"
        frame.write_bytes(b"x")
        return ScanResult([frame], {"mount_check_deg": math.nan})

    def detect(self, ctx, side, scan):
        self._step(ctx, f"detect_{side}")
        return Detection([FrameScore(ctx.rel(scan.frames[0]), self.scores[side])], self.scores[side])

    def flip(self, ctx):
        self._step(ctx, "flip")

    def sort(self, ctx, instruction, plate):
        self._step(ctx, f"sort:{instruction}")

    def next_cube(self, ctx):
        self._step(ctx, "next")
        self.cubes -= 1
        return self.cubes >= 0

    def go_idle(self, ctx):
        self.calls.append("idle")

    def emergency_stop(self):
        self.calls.append("estop")


def run(blocks, tmp_path, **kw):
    pipe = Pipeline(blocks, tmp_path, threshold=0.5, **kw)
    pipe.start()
    pipe.join(10)
    return pipe.snapshot()


def test_good_cube_goes_to_the_good_plate(tmp_path):
    blocks = FakeBlocks({"a": 0.2, "b": 0.3})
    s = run(blocks, tmp_path)
    assert blocks.calls == ["scan_a", "detect_a", "flip", "scan_b", "detect_b", "sort:sort the inspected cube in the blue plate", "idle"]
    assert s["verdict"]["defective"] is False and s["stats"]["good"] == 1 and not s["running"]


def test_defect_on_the_flipped_side_only_is_still_defective(tmp_path):
    blocks = FakeBlocks({"a": 0.2, "b": 0.8})
    s = run(blocks, tmp_path, prompt="sort anomalies in blue plate")
    assert s["verdict"]["defective"] and s["verdict"]["side"] == "flipped"
    assert blocks.calls[-2] == "sort:sort the inspected cube in the blue plate"


def test_a_failed_step_ends_the_cycle_without_sorting(tmp_path):
    blocks = FakeBlocks({"a": 0.2, "b": 0.3}, fail="flip")
    s = run(blocks, tmp_path)
    assert s["error"] == "flip broke" and s["stats"]["failed"] == 1
    assert not any(c.startswith("sort") for c in blocks.calls) and "idle" not in blocks.calls
    assert {x["id"]: x["status"] for x in s["stages"]}["flip"] == "failed"


def test_stop_interrupts_a_running_step_and_calls_emergency_stop(tmp_path):
    blocks = FakeBlocks({"a": 0.2, "b": 0.3}, hang="flip")
    pipe = Pipeline(blocks, tmp_path)
    pipe.start()
    while "flip" not in blocks.calls:
        pass
    pipe.stop()
    pipe.join(5)
    s = pipe.snapshot()
    assert not s["running"] and "estop" in blocks.calls and s["stats"]["history"][-1]["outcome"] == "stopped"


def test_loop_continues_while_a_next_cube_is_fetched(tmp_path):
    blocks = FakeBlocks({"a": 0.2, "b": 0.3}, cubes=2)
    s = run(blocks, tmp_path, use_next_cube=True, loop=True)
    assert s["stats"]["good"] == 3 and blocks.calls.count("next") == 3 and blocks.calls[-1] == "idle"


def test_threshold_is_inclusive_and_names_the_worse_side():
    assert decide(0.5, 0.1, 0.5)["defective"] and decide(0.5, 0.1, 0.5)["side"] == "top"
    assert not decide(0.49, 0.2, 0.5)["defective"]


def test_state_with_nan_is_still_valid_json_for_the_browser(tmp_path):
    s = run(FakeBlocks({"a": 0.2, "b": 0.3}), tmp_path)
    json.loads(dumps(s), parse_constant=lambda c: pytest.fail(f"{c} in the state"))
