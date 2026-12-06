"""The real blocks: the visual-servo scan script, the PatchCore check, and the Pi0.5 policies in Studio.

The arm has one serial port and two users: our scripts (scan, later the grasp block) and Studio (policies).
They take turns, and this file is where the hand-over happens:

    scan script runs          Studio environment UNLOADED (port and wrist camera free)
    policy runs               Studio environment LOADED (Studio owns the arm and the three cameras)

Studio keeps one policy in memory. Flip and sort are two Pi0.5 models, so each cube pays two model loads;
the time is measured and shown in the UI.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2

from pipeline import BlockError, Context, Detection, FrameScore, ScanResult, Stopped

REPO = Path(__file__).resolve().parents[2]


def _fill(parts: list[str], **values) -> list[str]:
    return [p.format(repo=REPO, **values) for p in parts]


class RealBlocks:
    name = "real"

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.proc: subprocess.Popen | None = None
        self.studio = None
        self._policy_running = False
        self.simulated_policies = cfg["studio"].get("simulate", False)
        if self.simulated_policies:
            self.name = "sim"
        else:
            from studio import StudioSession

            s = cfg["studio"]
            self.studio = StudioSession(s["url"], s["project_id"], s["environment_id"], s.get("hz", 10), log=self._studio_log)
        self._ctx: Context | None = None
        self._checker = None

    def _studio_log(self, msg: str, level: str = "info") -> None:
        if self._ctx:
            self._ctx.log(msg, level)

    @property
    def checker(self):
        if self._checker is None:
            from anomaly_check import AnomalyChecker

            a = self.cfg["anomaly"]
            models = {c: p.format(repo=REPO) for c, p in a["models"].items()}
            self._checker = AnomalyChecker(models, a.get("device", "GPU"), a.get("default_model"), a.get("colours"),
                                           a.get("aggregate", "mean"), a.get("zone_frac", 0.3), heat_max=a.get("heat_max"),
                                           brick_area=a.get("brick_area", (0.003, 0.12)))
        return self._checker

    def describe(self) -> dict:
        a, s, p = self.cfg["anomaly"], self.cfg["studio"], self.cfg["policy"]
        return {
            "arm": self.cfg["arm"].get("port", "?") if not self.cfg["scan"].get("sim") else "MuJoCo sim",
            "scan": "visual_servo/real_servo.py" + (" --sim" if self.cfg["scan"].get("sim") else ""),
            "detector": f"PatchCore · OpenVINO {a.get('device', 'GPU')} · models: {', '.join(a['models'])}",
            "policies": "timers (no Studio)" if self.simulated_policies else f"Studio {s['url']} · {s.get('backend', 'openvino')} {s.get('device', 'GPU')}",
            "flip_model": p["flip"].get("name", p["flip"].get("model_id", "")),
            "sort_model": p["sort"].get("name", p["sort"].get("model_id", "")),
        }

    # ---- subprocess blocks (scan, grasp): exit code + result JSON, like align_cube / approach_cube -------------

    def _run_script(self, ctx: Context, stage: str, cmd: list[str], timeout: float, watch_dir: Path | None = None, label: str = "wrist") -> int:
        ctx.log("$ " + " ".join(cmd))
        env = {**os.environ, **{k: str(v) for k, v in self.cfg["scan"].get("env", {}).items()}}
        self.proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     start_new_session=True)
        proc = self.proc

        def pump() -> None:
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    ctx.log(line, "script")
                    ctx.progress(stage, last_line=line[:140])

        threading.Thread(target=pump, daemon=True).start()
        t0, seen = time.time(), 0
        try:
            while proc.poll() is None:
                ctx.sleep(0.2)
                if watch_dir:
                    frames = sorted(watch_dir.glob("**/scan/*.png"))
                    if len(frames) != seen:
                        seen = len(frames)
                        ctx.progress(stage, phase="SCAN", frames=seen)
                        ctx.publish(live={"t": time.time(), "views": [{"src": ctx.rel(frames[-1]), "label": f"{label} · scan frame {seen}"}]})
                if time.time() - t0 > timeout:
                    self._interrupt()
                    raise BlockError(f"{stage}: the script gave no result after {timeout:.0f} s and was stopped")
        except Stopped:
            self._interrupt()
            raise
        finally:
            self.proc = None
        return proc.returncode

    def _interrupt(self) -> None:
        """Ctrl-C to the script: real_servo then holds the arm with torque on and closes the port."""
        proc = self.proc
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def scan(self, ctx: Context, side: str) -> ScanResult:
        self._ctx = ctx
        self._release_arm(ctx)
        sc = self.cfg["scan"]
        out = ctx.dir / f"scan_{side}"
        out.mkdir(parents=True, exist_ok=True)
        cmd = _fill(sc["command"], out=out, port=self.cfg["arm"].get("port", ""))
        ctx.progress(f"scan_{side}", phase="CENTER + DESCEND")
        code = self._run_script(ctx, f"scan_{side}", cmd, sc.get("timeout_s", 120), out)
        frames = sorted(out.glob("**/scan/*.png"))
        results = sorted(out.glob("**/result_*.json"))
        info = {}
        if results:
            import json

            r = json.loads(results[-1].read_text())
            info = {k: r[k] for k in ("success", "reason", "centered_err_px", "final_tcp_z", "mount_check_deg", "scan_frames") if k in r}
            if not r.get("success"):
                raise BlockError(f"scan did not finish: {r.get('reason') or 'no reason given'}")
        if code != 0 and not frames:
            raise BlockError(f"scan script exited with code {code}")
        if len(frames) < sc.get("min_frames", 4):
            raise BlockError(f"scan gave {len(frames)} frames, need at least {sc.get('min_frames', 4)}")
        return ScanResult(frames, info)

    def detect(self, ctx: Context, side: str, scan: ScanResult) -> Detection:
        out = ctx.dir / f"detect_{side}"
        stage = f"detect_{side}"

        def on_frame(i, r):
            ctx.check()
            ctx.progress(stage, frames_done=i + 1, frames_total=len(scan.frames))

        results, score, info = self.checker.score_scan(scan.frames, out, on_frame)
        if score is None:
            raise BlockError("no brick found in any scan frame: " + "; ".join(sorted({r.why for r in results})))
        if info.get("warning"):
            ctx.log(info["warning"], "warn")
        frames = [FrameScore(ctx.rel(p), r.score if r.score is not None else 0.0,
                             ctx.rel(out / f"{p.stem}.jpg") if r.score is not None else None, r.score is not None)
                  for p, r in zip(scan.frames, results)]
        return Detection(frames, score, info)

    # ---- policies ------------------------------------------------------------------------------------------

    def _release_arm(self, ctx: Context) -> None:
        if self.studio and self.studio.environment_loaded:
            ctx.log("Studio releases the arm and the cameras")
            self.studio.unload_environment()
            time.sleep(self.cfg["studio"].get("release_wait_s", 1.0))

    def _policy(self, ctx: Context, stage: str, key: str, instruction: str) -> dict:
        self._ctx = ctx
        p = self.cfg["policy"][key]
        name, limit = p.get("name", key), float(p.get("max_s", 20))
        pub = {"name": name, "instruction": instruction, "limit": limit, "device": self.cfg["studio"].get("device", "GPU")}
        if self.simulated_policies:
            ctx.publish(policy={**pub, "state": "running", "elapsed": 0, "simulated": True})
            ctx.log(f"{name}: simulated ({p.get('sim_s', 3)} s), Studio is not used in this mode", "warn")
            ctx.sleep(float(p.get("sim_s", 3)))
            ctx.publish(policy=None)
            return {"instruction": instruction, "ended_by": "simulated", "seconds": p.get("sim_s", 3)}

        st, s = self.studio, self.cfg["studio"]
        from studio import StudioError

        try:
            ctx.publish(policy={**pub, "state": "connecting", "elapsed": 0})
            ctx.progress(stage, phase="station")
            st.load_environment()
            ctx.check()
            load_s = 0.0
            if st.loaded_model() != p["model_id"]:
                ctx.log(f"Loading {name} on {s.get('backend', 'openvino')} {s.get('device', 'GPU')} (Pi0.5: this takes a while)")
                ctx.progress(stage, phase="loading model")
                done = threading.Event()

                def tick(t0=time.time()):
                    while not done.wait(0.5):
                        ctx.publish(policy={**pub, "state": "loading", "elapsed": round(time.time() - t0, 1)})

                threading.Thread(target=tick, daemon=True).start()
                try:
                    load_s = st.load_model(p["model_id"], s.get("backend", "openvino"), s.get("device", "GPU"), s.get("load_timeout_s", 420))
                finally:
                    done.set()
                ctx.log(f"{name} loaded in {load_s:.0f} s")
            ctx.check()
            ctx.progress(stage, phase="running", load_s=round(load_s, 1))
            self._policy_running = True
            st.status.pop("control", None)
            st.start_policy(instruction, p.get("hz", 30), p.get("mode", "sync"), p.get("grace_s", 3))
            ended_by, seconds = self._watch(ctx, pub, p)
            st.hold()
            self._policy_running = False
            ctx.publish(policy=None)
            return {"instruction": instruction, "ended_by": ended_by, "seconds": round(seconds, 1), "load_s": round(load_s, 1)}
        except StudioError as e:
            raise BlockError(f"{name}: {e}") from e
        finally:
            if self._policy_running:
                try:
                    st.hold()
                except Exception:
                    pass
                self._policy_running = False

    def _watch(self, ctx: Context, pub: dict, p: dict) -> tuple[str, float]:
        """A policy never reports "done". The rollout ends when the arm has stopped moving for a while
        (after min_s), or at max_s. Joint positions are in degrees (gripper in %)."""
        st = self.studio
        t0 = time.time()
        min_s, max_s = float(p.get("min_s", 6)), float(p.get("max_s", 20))
        still_s, still_deg = float(p.get("still_s", 1.5)), float(p.get("still_deg", 1.5))
        history: list[tuple[float, dict]] = []
        last_live, obs_n, last_t = 0.0, 0, 0.0
        while True:
            ctx.sleep(0.05)
            now = time.time()
            el = now - t0
            fail = st.policy_failed()
            if fail:
                raise BlockError(f"{pub['name']} stopped: {fail}")
            if st.joints_t != last_t:
                last_t, obs_n = st.joints_t, obs_n + 1
                history.append((now, dict(st.joints)))
                history = [h for h in history if now - h[0] <= still_s + 0.3]
            moved = None
            if history and now - history[0][0] >= still_s:
                keys = history[-1][1].keys()
                moved = max(max(h[1][k] for h in history) - min(h[1][k] for h in history) for k in keys)
            if now - last_live > 0.2:
                last_live = now
                views = []
                for key, (_, jpeg) in sorted(st.frames.items()):
                    (ctx.dir / f"live_{key}.jpg").write_bytes(jpeg)
                    views.append({"src": ctx.rel(ctx.dir / f"live_{key}.jpg"), "label": key})
                ctx.publish(live={"t": now, "views": views},
                            policy={**pub, "state": "running", "elapsed": round(el, 1), "moved_deg": None if moved is None else round(moved, 1),
                                    "joints": {k.replace(".pos", ""): round(v, 1) for k, v in st.joints.items()}})
            if el >= min_s and moved is not None and moved < still_deg:
                return "arm at rest", el
            if el >= max_s:
                ctx.log(f"{pub['name']}: time limit {max_s:.0f} s reached, stopping the policy", "warn")
                return "time limit", el

    def flip(self, ctx: Context) -> dict:
        return self._policy(ctx, "flip", "flip", self.cfg["policy"]["flip"].get("instruction", "flip side"))

    def sort(self, ctx: Context, instruction: str, plate: str) -> dict:
        return self._policy(ctx, "sort", "sort", instruction)

    def next_cube(self, ctx: Context) -> bool:
        """Grasp block (approach_cube.py, exit 0 = brick in the jaws) then the grasp-to-place policy."""
        nx = self.cfg.get("next", {})
        if not nx.get("command"):
            raise BlockError("the picker is not configured ([next] in the config)")
        self._release_arm(ctx)
        out = ctx.dir / "next"
        out.mkdir(exist_ok=True)
        code = self._run_script(ctx, "next", _fill(nx["command"], out=out, port=self.cfg["arm"].get("port", "")), nx.get("timeout_s", 90))
        if code == 1:
            ctx.log("No brick gripped: the unsorted plate looks empty")
            return False
        if code != 0:
            raise BlockError(f"grasp block exited with code {code}")
        if "place" in self.cfg["policy"]:
            self._policy(ctx, "next", "place", self.cfg["policy"]["place"].get("instruction", "place the cube on the inspection zone"))
        return True

    def go_idle(self, ctx: Context) -> None:
        self._release_arm(ctx)  # Studio parks the follower when it disconnects

    def emergency_stop(self) -> None:
        self._interrupt()
        if self.studio and self._policy_running:
            try:
                self.studio.hold()
            except Exception:
                pass

    def close(self) -> None:
        self._interrupt()
        if self.studio:
            self.studio.close()
