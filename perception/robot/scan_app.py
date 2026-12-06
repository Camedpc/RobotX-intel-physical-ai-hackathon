r"""Web page to test bricks: one click runs a three-point scan on the arm, then shows the anomaly heat on every frame.

    .venv\Scripts\python.exe perception\robot\scan_app.py        then open http://127.0.0.1:8793

The scan is scan3.py (find the brick, place the wrist, three-point path); the heat is heat.py, run with the Python
that has OpenVINO. One scan at a time. The stop button writes the same STOP file as the live view's emergency button.
"""
import json, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; SCANS = ROOT / "outputs" / "scans3"; PORT = 8793
HEAT_PY = Path(r"C:\Users\camille\code\.venv-station-x64\Scripts\python.exe"); STOPF = ROOT / "outputs" / "live" / "STOP"      # same file as armlib.STOPF: the arm scripts watch it
S = dict(running=False, step="", name="", log=[], error="", t0=0.0); LOCK = threading.Lock()


def say(line): S["log"] = (S["log"] + [line])[-12:]


def job(name, label, note):
    out = SCANS / name
    try:
        S["step"] = "finding the brick and placing the wrist above it"
        p = subprocess.Popen([sys.executable, "-u", str(HERE / "scan3.py"), name, "--label", label, "--note", note], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        def watch():
            while p.poll() is None:
                if (out / "sweep_states.npy").exists(): S["step"] = "writing the recording"
                elif (out / "plan.json").exists(): S["step"] = "turning round the brick"
                elif (out / "place" / "log.json").exists(): S["step"] = "planning the three points (about 20 s)"
                time.sleep(0.3)
        threading.Thread(target=watch, daemon=True).start()
        for line in p.stdout:
            if line.strip(): say(line.strip())
        if p.wait() != 0 or not (out / "sweep_states.npy").exists(): S["error"] = S["log"][-1] if S["log"] else "the scan failed"; return
        S["step"] = "computing the heat maps"
        r = subprocess.run([str(HEAT_PY), str(HERE / "heat.py"), str(out)], capture_output=True, text=True); say((r.stdout.strip() or r.stderr.strip()).splitlines()[-1] if (r.stdout + r.stderr).strip() else "")
        if r.returncode != 0: S["error"] = "heat maps failed: " + (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "")
    except Exception as e: S["error"] = repr(e)
    finally: S["running"] = False; S["step"] = ""


def scans():
    m = json.load(open(SCANS / "manifest.json"))["scans"] if (SCANS / "manifest.json").exists() else []
    return [dict(s, heat=(SCANS / s["scan"] / "heat.json").exists()) for s in reversed(m)]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, body, ctype="application/json", code=200):
        if not isinstance(body, bytes): body = (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/": return self.send((HERE / "scan_app.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/api/state": return self.send(dict(S, elapsed=round(time.time() - S["t0"], 1) if S["running"] else 0, scans=scans(), model=(SCANS / "model" / "memory_bank.npy").exists()))
        if p == "/live.jpg":
            try: return self.send((ROOT / "outputs" / "live" / "latest.jpg").read_bytes(), "image/jpeg")
            except OSError: return self.send(b"", "image/jpeg", 503)
        if p.startswith("/scan/"):
            f = (SCANS / p[6:]).resolve()
            if SCANS.resolve() in f.parents and f.is_file(): return self.send(f.read_bytes(), {".jpg": "image/jpeg", ".json": "application/json"}.get(f.suffix, "application/octet-stream"))
        self.send({"error": "not found"}, code=404)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/api/stop": STOPF.parent.mkdir(parents=True, exist_ok=True); STOPF.write_text("stop"); say("STOP sent: the arm holds its position"); return self.send({"ok": True})
        if self.path == "/api/scan":
            with LOCK:
                if S["running"]: return self.send({"error": "a scan is already running"}, code=409)
                name = time.strftime("scan_%m%d_%H%M%S"); label = body.get("label") if body.get("label") in ("good", "defect", "unknown") else "unknown"
                S.update(running=True, step="starting", name=name, log=[], error="", t0=time.time())
            threading.Thread(target=job, args=(name, label, str(body.get("note", ""))[:200]), daemon=True).start(); return self.send({"name": name})
        self.send({"error": "not found"}, code=404)


if __name__ == "__main__":
    print(f"http://127.0.0.1:{PORT}"); ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
