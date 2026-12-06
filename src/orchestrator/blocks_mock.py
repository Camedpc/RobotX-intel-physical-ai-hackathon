"""Stand-in blocks: the whole cycle with drawn images and timers, no arm, no cameras, no models.

For working on the pipeline and the UI, and for showing the flow when the arm is busy. Everything here is
made up: the frames are drawings and the scores are derived from whether the drawing has a defect.
"""

from __future__ import annotations

import math
import random
import time

import cv2
import numpy as np

from pipeline import BlockError, Context, Detection, FrameScore, ScanResult

W, H = 640, 480
COLOURS = [(60, 160, 40), (40, 60, 210), (200, 120, 30), (40, 200, 230), (150, 60, 160)]  # BGR


class MockBlocks:
    name = "mock"

    def __init__(self, speed: float = 1.0, seed: int | None = None, fail_rate: float = 0.0, cubes: int = 3) -> None:
        self.speed, self.fail_rate = speed, fail_rate
        self.rng = random.Random(seed)
        self.cubes_left = cubes
        self._new_cube()

    def describe(self) -> dict:
        return {"arm": "none (mock)", "scan": "drawn frames", "detector": "made-up scores", "policies": "timers",
                "note": "Demo mode: nothing here is measured"}

    def _new_cube(self) -> None:
        self.colour = self.rng.choice(COLOURS)
        self.defect_side = self.rng.choice([None, None, "a", "b"])  # half the cubes are good
        self.defect_at = (self.rng.uniform(-0.25, 0.25), self.rng.uniform(-0.25, 0.25))
        self.yaw0 = self.rng.uniform(0, 90)

    # ---- drawing -----------------------------------------------------------------------------------------

    def _frame(self, side: str, deg: float) -> tuple[np.ndarray, tuple[int, int] | None]:
        img = np.full((H, W, 3), 205, np.uint8)
        img = cv2.add(img, self._noise())
        cv2.ellipse(img, (90, 40), (260, 200), 0, 0, 360, (235, 170, 60), -1)  # a plate at the edge of the view
        tilt = 0.75 + 0.25 * math.cos(math.radians(deg))
        c, s = math.cos(math.radians(self.yaw0 + deg)), math.sin(math.radians(self.yaw0 + deg))
        centre = np.array([W / 2 + 40 * math.sin(math.radians(deg)), H / 2 - 20])
        half = 62

        def at(u: float, v: float) -> tuple[int, int]:
            x, y = u * half * 2, v * half * 2 * tilt
            return int(centre[0] + c * x - s * y), int(centre[1] + s * x + c * y)

        quad = np.array([at(-.5, -.5), at(.5, -.5), at(.5, .5), at(-.5, .5)])
        cv2.fillConvexPoly(img, quad + 6, (120, 120, 120))  # shadow
        cv2.fillConvexPoly(img, quad, self.colour)
        dark = tuple(int(v * 0.6) for v in self.colour)
        light = tuple(min(255, int(v * 1.25)) for v in self.colour)
        cv2.polylines(img, [quad], True, dark, 2, cv2.LINE_AA)
        if side == "a":  # studs up
            for u, v in ((-.25, -.25), (.25, -.25), (.25, .25), (-.25, .25)):
                cv2.circle(img, at(u, v), 17, dark, -1, cv2.LINE_AA)
                cv2.circle(img, at(u - .02, v - .02), 15, light, -1, cv2.LINE_AA)
        else:  # hollow side up
            inner = np.array([at(-.38, -.38), at(.38, -.38), at(.38, .38), at(-.38, .38)])
            cv2.fillConvexPoly(img, inner, dark)
            cv2.circle(img, at(0, 0), 20, self.colour, 4, cv2.LINE_AA)
        spot = None
        if self.defect_side == side:
            spot = at(*self.defect_at)
            for k in range(3):  # a scratch
                p = (spot[0] - 22 + 16 * k, spot[1] - 10 + self.rng.randint(-4, 4) + 8 * k)
                q = (p[0] + 20, p[1] + 9)
                cv2.line(img, p, q, (25, 25, 30), 3, cv2.LINE_AA)
        for x0 in (250, 392):  # the jaws at the bottom of the wrist view
            cv2.fillConvexPoly(img, np.array([(x0 - 60, H), (x0 - 12, 350), (x0 + 12, 350), (x0 + 30, H)]), (150, 150, 150))
        return img, spot

    @staticmethod
    def _noise() -> np.ndarray:
        return np.random.default_rng().integers(0, 8, (H, W, 3), dtype=np.uint8)

    # ---- blocks ------------------------------------------------------------------------------------------

    def _maybe_fail(self, what: str) -> None:
        if self.rng.random() < self.fail_rate:
            raise BlockError(f"{what} failed (injected by --mock-fail-rate)")

    def scan(self, ctx: Context, side: str) -> ScanResult:
        out = ctx.dir / f"scan_{side}"
        out.mkdir(parents=True, exist_ok=True)
        stage = f"scan_{side}"
        for phase, secs in (("START", 0.8), ("PROBE", 1.0), ("CENTER", 1.5), ("DESCEND", 1.5)):
            ctx.progress(stage, phase=phase)
            img, _ = self._frame(side, -90)
            cv2.imwrite(str(ctx.dir / "live.jpg"), img)
            ctx.publish(live={"t": time.time(), "views": [{"src": ctx.rel(ctx.dir / "live.jpg"), "label": f"wrist · {phase}"}]})
            ctx.sleep(secs / self.speed)
        self._maybe_fail("Scan")
        frames, self._spots = [], {}
        for i, deg in enumerate(range(0, 181, 15)):
            ctx.progress(stage, phase="SCAN", swept_deg=deg, frames=i + 1)
            img, spot = self._frame(side, deg - 90)
            p = out / f"scan_0_{deg:03d}deg.png"
            cv2.imwrite(str(p), img)
            frames.append(p)
            self._spots[p.name] = spot
            ctx.publish(live={"t": time.time(), "views": [{"src": ctx.rel(p), "label": f"wrist · SCAN {deg}°"}]})
            ctx.sleep(0.45 / self.speed)
        return ScanResult(frames, {"centered_err_px": round(self.rng.uniform(3, 8), 1), "final_tcp_z": 0.10})

    def detect(self, ctx: Context, side: str, scan: ScanResult) -> Detection:
        out = ctx.dir / f"detect_{side}"
        out.mkdir(parents=True, exist_ok=True)
        scores = []
        for i, p in enumerate(scan.frames):
            ctx.check()
            spot = self._spots.get(p.name)
            score = self.rng.uniform(0.62, 0.93) if spot else self.rng.uniform(0.08, 0.34)
            img = cv2.imread(str(p))
            heat = np.zeros((H, W), np.float32)
            if spot:
                cv2.circle(heat, spot, 34, float(score), -1)
            heat = cv2.GaussianBlur(heat, (0, 0), 16)
            colour = cv2.applyColorMap((np.clip(heat / max(heat.max(), 1e-6), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            alpha = (np.clip(heat * 1.6, 0, 0.75))[..., None]
            over = (img * (1 - alpha) + colour * alpha).astype(np.uint8)
            cv2.imwrite(str(out / f"{p.stem}.jpg"), over)
            scores.append(FrameScore(ctx.rel(p), round(score, 3), ctx.rel(out / f"{p.stem}.jpg")))
            ctx.progress(f"detect_{side}", frames_done=i + 1, frames_total=len(scan.frames))
            ctx.sleep(0.12 / self.speed)
        top = sorted(s.score for s in scores)[-3:]
        return Detection(scores, round(sum(top) / len(top), 3), {"aggregation": "mean of the 3 highest frames", "device": "mock"})

    def _policy(self, ctx: Context, stage: str, name: str, instruction: str, seconds: float) -> dict:
        ctx.publish(policy={"name": name, "instruction": instruction, "state": "loading", "elapsed": 0, "limit": seconds})
        ctx.sleep(1.2 / self.speed)
        self._maybe_fail(name)
        steps = int(seconds * 10 / self.speed)
        for i in range(steps):
            ctx.publish(policy={"name": name, "instruction": instruction, "state": "running", "elapsed": round(i / 10 * self.speed, 1),
                                "limit": seconds, "fps": round(self.rng.uniform(26, 30), 1), "device": "mock"})
            ctx.sleep(0.1)
        ctx.publish(policy=None)
        return {"seconds": seconds, "instruction": instruction, "ended_by": "timer"}

    def flip(self, ctx: Context) -> dict:
        return self._policy(ctx, "flip", "Pi0.5 flip", "flip side", 6.0)

    def sort(self, ctx: Context, instruction: str, plate: str) -> dict:
        return self._policy(ctx, "sort", "Pi0.5 sort", instruction, 7.0)

    def next_cube(self, ctx: Context) -> bool:
        ctx.progress("next", cubes_left=self.cubes_left)
        ctx.sleep(1.0 / self.speed)
        if self.cubes_left <= 0:
            ctx.log("Unsorted plate is empty")
            return False
        self.cubes_left -= 1
        ctx.sleep(3.0 / self.speed)
        self._new_cube()
        ctx.progress("next", cubes_left=self.cubes_left)
        return True

    def go_idle(self, ctx: Context) -> None:
        ctx.sleep(0.8 / self.speed)
        self._new_cube()

    def emergency_stop(self) -> None:
        pass
