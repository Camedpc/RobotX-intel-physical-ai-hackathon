"""The web side: one page, the state as server-sent events, the run images, and five operator commands.

    GET  /                 the page (ui.html)
    GET  /api/events       state snapshots, pushed on every change (SSE)
    GET  /api/state        the same, once
    GET  /runs/<path>      scan frames, heat maps, live views
    POST /api/start | /api/stop | /api/prompt {prompt} | /api/threshold {threshold} | /api/options {use_next_cube, loop}

Standard library only, one thread per connection: the page count is one or two.
"""

from __future__ import annotations

import json
import math
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pipeline import Pipeline

HERE = Path(__file__).resolve().parent


def dumps(obj) -> bytes:
    """JSON the browser accepts: NaN and infinity (a scan result can hold them) become null."""
    def clean(v):
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v

    return json.dumps(clean(obj), allow_nan=False, default=str).encode()


def make_server(pipe: Pipeline, host: str, port: int) -> ThreadingHTTPServer:
    runs = pipe.runs_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # the pipeline log is the log
            pass

        def _send(self, body: bytes, ctype: str, status: int = 200, cache: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status: int = 200) -> None:
            self._send(dumps(obj), "application/json", status)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send((HERE / "ui.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._json(pipe.snapshot())
            elif path == "/api/events":
                self._events()
            elif path.startswith("/runs/"):
                target = (runs / path[len("/runs/"):]).resolve()
                if runs not in target.parents or not target.is_file():
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                    return
                try:
                    data = target.read_bytes()  # a live view may be rewritten while we read: retry once
                except OSError:
                    data = target.read_bytes()
                live = target.name.startswith("live")
                self._send(data, mimetypes.guess_type(target.name)[0] or "application/octet-stream",
                           cache="no-store" if live else "max-age=3600")
            else:
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def _events(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            changed = threading.Event()
            changed.set()
            unsubscribe = pipe.subscribe(lambda _snap: changed.set())
            try:
                while True:
                    if changed.wait(10):
                        changed.clear()
                        self.wfile.write(b"data: " + dumps(pipe.snapshot()) + b"\n\n")
                    else:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    threading.Event().wait(0.06)  # at most ~15 pushes a second
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                unsubscribe()
                self.close_connection = True

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                self._json({"error": "body is not JSON"}, HTTPStatus.BAD_REQUEST)
                return
            path = self.path.split("?", 1)[0]
            try:
                if path == "/api/start":
                    self._json({"started": pipe.start()})
                elif path == "/api/stop":
                    pipe.stop()
                    self._json({"ok": True})
                elif path == "/api/prompt":
                    self._json(pipe.set_prompt(str(body.get("prompt", ""))[:300]))
                elif path == "/api/threshold":
                    pipe.set_threshold(float(body["threshold"]))
                    self._json({"ok": True})
                elif path == "/api/options":
                    pipe.set_options(**body)
                    self._json({"ok": True})
                else:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except (KeyError, ValueError, TypeError) as e:
                self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)

    ThreadingHTTPServer.daemon_threads = True
    return ThreadingHTTPServer((host, port), Handler)
