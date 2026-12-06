"""Drive a Physical AI Studio runtime session from outside: load the station, load a policy, run it, stop it.

Studio has no REST call for inference. One WebSocket per session does everything, and closing it tears the
session down (application/backend/src/api/runtime_ws.py in physical-ai-studio):

    ws://127.0.0.1:7860/api/projects/<project>/runtime/ws?hz=10
    -> {"command": "load_environment", "request_id", "environment": {...}}     robot + cameras claimed
    -> {"command": "load_model", "request_id", "model_id", "backend", "device"}  minutes for Pi0.5
    -> {"command": "set_control", "control": {"type": "model", "task": ...}}     the arm moves
    -> {"command": "set_control", "control": null}                               the arm holds
    -> {"command": "unload_environment"}       serial port released, the model STAYS loaded
    <- {"type": "ack" | "state" | "status" | "error"} and binary observations (joints + camera JPEGs)

Only one model fits in a session, and only one session can hold the arm. A policy never says "done":
the caller decides when a rollout is over (see run_policy in blocks_real.py).
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
import uuid


class StudioError(Exception):
    pass


class StudioSession:
    def __init__(self, base_url: str, project_id: str, environment_id: str, hz: float = 10, log=print) -> None:
        self.base, self.project, self.env_id, self.hz, self.log = base_url.rstrip("/"), project_id, environment_id, hz, log
        self.ws = None
        self._reader: threading.Thread | None = None
        self._send_lock = threading.Lock()
        self._acks: dict[str, dict] = {}
        self._ack_event = threading.Condition()
        self.state: dict = {}
        self.status: dict[str, dict] = {}  # component -> {"state", "error", "t"}
        self.joints: dict[str, float] = {}
        self.joints_t = 0.0
        self.frames: dict[str, tuple[float, bytes]] = {}  # camera key -> (time, JPEG)
        self.dead: str | None = None
        self.environment_loaded = False

    # ---- REST ----------------------------------------------------------------------------------------------

    def get(self, path: str):
        with urllib.request.urlopen(f"{self.base}{path}", timeout=10) as r:
            return json.loads(r.read())

    def environment_draft(self) -> dict:
        env = self.get(f"/api/projects/{self.project}/environments/{self.env_id}")
        return {"id": env["id"], "name": env["name"],
                "robots": [{"robot_id": r["robot"]["id"], "tele_operator": {"type": "none"}} for r in env["robots"]],
                "cameras": [{"camera_id": c["id"]} for c in env["cameras"]]}

    # ---- socket --------------------------------------------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self.ws is not None and self.dead is None

    def connect(self) -> None:
        if self.connected:
            return
        from websockets.sync.client import connect

        url = self.base.replace("http", "ws", 1) + f"/api/projects/{self.project}/runtime/ws?hz={self.hz:g}"
        self.dead, self.environment_loaded = None, False
        self.ws = connect(url, max_size=None, open_timeout=10)
        self._reader = threading.Thread(target=self._read, name="studio-ws", daemon=True)
        self._reader.start()

    def close(self) -> None:
        """Ends the session: Studio unloads the policy and disconnects the arm and the cameras."""
        ws, self.ws = self.ws, None
        self.environment_loaded = False
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def _read(self) -> None:
        ws = self.ws
        try:
            for msg in ws:
                if isinstance(msg, (bytes, bytearray)):
                    self._observation(bytes(msg))
                    continue
                m = json.loads(msg)
                kind = m.get("type")
                if kind == "ack":
                    with self._ack_event:
                        self._acks[m["request_id"]] = m
                        self._ack_event.notify_all()
                elif kind == "state":
                    self.state = m["data"]
                elif kind == "status":
                    self.status[m["component"]] = {"state": m["state"], "error": m.get("error"), "t": time.time()}
                    if m["state"] == "failed":
                        self.log(f"Studio: {m['component']} failed: {m.get('error')}", "error")
                elif kind == "error":
                    self.log(f"Studio error ({m.get('component')}): {m.get('message')}", "error")
                    if not m.get("session_alive", True):
                        self.dead = m.get("message") or "session closed by Studio"
        except Exception as e:
            if self.ws is ws:
                self.dead = f"socket closed: {e}"
        finally:
            if self.ws is ws and self.dead is None:
                self.dead = "socket closed"
            with self._ack_event:
                self._ack_event.notify_all()

    def _observation(self, b: bytes) -> None:
        n = int.from_bytes(b[:4], "big")
        head = json.loads(b[4 : 4 + n])
        if head.get("state"):
            self.joints, self.joints_t = head["state"], time.time()
        off = 4 + n
        for f in head.get("frames", []):
            self.frames[f["key"]] = (time.time(), b[off : off + f["size"]])
            off += f["size"]

    def cmd(self, command: str, timeout: float = 60, **fields) -> dict:
        if not self.connected:
            raise StudioError(self.dead or "not connected to Studio")
        rid = uuid.uuid4().hex
        with self._send_lock:
            self.ws.send(json.dumps({"command": command, "request_id": rid, **fields}))
        end = time.time() + timeout
        with self._ack_event:
            while rid not in self._acks:
                if self.dead:
                    raise StudioError(f"{command}: {self.dead}")
                left = end - time.time()
                if left <= 0:
                    raise StudioError(f"{command}: no answer from Studio after {timeout:.0f} s")
                self._ack_event.wait(min(left, 0.5))
            ack = self._acks.pop(rid)
        if not ack.get("ok"):
            err = ack.get("error") or {}
            raise StudioError(f"{command}: {err.get('message')} [{err.get('error_code')}]")
        return ack.get("result") or {}

    # ---- commands ------------------------------------------------------------------------------------------

    def load_environment(self, timeout: float = 90) -> None:
        """Claim the arm and the cameras. Fails if the Studio UI (or a script) still holds them."""
        self.connect()
        if self.environment_loaded:
            return
        self.status.pop("environment", None)
        self.frames.clear()
        t0 = time.time()
        self.cmd("load_environment", timeout, environment=self.environment_draft(), unload_incompatible=False)
        while time.time() - t0 < timeout:  # the ack can come before every device is up
            st = self.status.get("environment", {})
            failed = [f"{c}: {s.get('error')}" for c, s in self.status.items() if c.startswith("environment") and s["state"] == "failed"]
            if failed:
                raise StudioError("station did not come up: " + "; ".join(failed))
            cams = [c["key"] for c in (self.state.get("environment") or {}).get("cameras", [])]
            if (st.get("state") == "running" or self.joints_t > t0) and all(k in self.frames for k in cams):
                self.environment_loaded = True
                return
            if self.dead:
                raise StudioError(self.dead)
            time.sleep(0.1)
        raise StudioError("station did not come up in time (cameras without frames?)")

    def unload_environment(self) -> None:
        """Release the serial port and the cameras; the loaded policy stays in memory."""
        if self.connected and self.environment_loaded:
            self.cmd("unload_environment", 60)
        self.environment_loaded = False

    def loaded_model(self) -> str | None:
        return (self.state.get("model") or {}).get("model_id")

    def load_model(self, model_id: str, backend: str = "openvino", device: str = "GPU", timeout: float = 420) -> float:
        """Returns the seconds it took (0 if it was already loaded)."""
        if self.loaded_model() == model_id:
            return 0.0
        t0 = time.time()
        self.cmd("load_model", timeout, model_id=model_id, backend=backend, device=device)
        return time.time() - t0

    def start_policy(self, task: str, hz: float = 30, mode: str = "sync", grace_s: float = 3) -> None:
        self.status.pop("control", None)
        self.cmd("set_control", 60, control={"type": "model", "task": task, "hz": hz,
                                             "execution": {"mode": mode, "request_threshold": 0.5}, "grace_s": grace_s})

    def hold(self) -> None:
        """Stop the policy; the follower holds its measured pose."""
        if self.connected:
            self.cmd("set_control", 20, control=None)

    def policy_failed(self) -> str | None:
        for comp in ("control", "model", "environment"):
            st = self.status.get(comp)
            if st and st["state"] == "failed":
                return f"{comp}: {st.get('error')}"
        return self.dead
