r"""Test bench in the browser: one click scans the brick with a chosen path on the arm, then shows the brick flattened,
photo and anomaly heat side by side, for one of the two Anomalib models.

    .venv\Scripts\python.exe perception\robot\traj\inspect_app.py       then open http://127.0.0.1:8796

Steps of a scan (each a script of this folder or its parent): inspect_brick.py (find the brick, wrist above it),
run_method.py METHOD --go (the path, with its safety stops), poses_kin.py, heat_ov.py (OpenVINO Python), unfold.py.
The STOP button writes outputs/live/STOP, the file every arm script watches: the arm holds where it is.
"""
import json, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; SCANS = ROOT / "outputs" / "scans4"; PORT = 8796; STOPF = ROOT / "outputs" / "live" / "STOP"
OVPY = r"C:\Users\camille\code\.venv-station-x64\Scripts\python.exe"
MODELS = {"r18": dict(name="PatchCore ResNet18", dir=ROOT / "outputs/scans3/model_anomalib_r18", step=1, note="about 15 s for a scan"),
          "wr50": dict(name="PatchCore wide-ResNet50", dir=ROOT / "outputs/scans3/model_anomalib_wr50", step=2, note="about 35 s, one frame in two")}
S = dict(running=False, step="", name="", log=[], error="", t0=0.0); LOCK = threading.Lock()


def run(cmd, step):
    S["step"] = step; p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(ROOT)); last = ""
    for line in p.stdout:
        if line.strip(): last = line.strip(); S["log"] = (S["log"] + [last])[-10:]
    if p.wait() != 0: raise RuntimeError(last or step + " failed")


def process(out, model):
    if not (out / "poses.npz").exists(): run([sys.executable, str(HERE / "poses_kin.py"), str(out)], "finding the brick in every frame")
    if not (out / f"heat_{model}.npz").exists(): run([OVPY, str(HERE / "heat_ov.py"), str(out), str(MODELS[model]["dir"]), model, "--step", str(MODELS[model]["step"])], f"anomaly maps, {MODELS[model]['name']} ({MODELS[model]['note']})")
    run([sys.executable, str(HERE / "unfold.py"), str(out), model], "flattening the brick")


def job(name, method, model, label, note, scan):
    out = SCANS / name
    try:
        if scan:
            # one program: find the brick, go above it with the wrist already at the start of the turn, turn, come back to rest
            run([sys.executable, "-u", str(HERE.parent / "inspect_brick.py"), str(out / "place"), "--go", "--no-sweep", "--hue", "any", "--wind", "minus", "--then", method, str(out)], f"finding the brick, turning round it ({method}), back to rest")
            mf = SCANS / "manifest.json"; m = json.load(open(mf)) if mf.exists() else []
            json.dump(m + [dict(scan=name, method=method, label=label, note=note, time=time.strftime("%Y-%m-%d %H:%M:%S"))], open(mf, "w"), indent=1)
        process(out, model)
    except Exception as e: S["error"] = str(e)
    finally: S["running"] = False; S["step"] = ""


def scans():
    mf = SCANS / "manifest.json"; m = json.load(open(mf)) if mf.exists() else []
    return [dict(s, done=[k for k in MODELS if (SCANS / s["scan"] / f"flat_{k}.json").exists()]) for s in reversed(m)]


def start(name, method, model, label, note, scan):
    with LOCK:
        if S["running"]: return False
        S.update(running=True, step="starting", name=name, log=[], error="", t0=time.time())
    threading.Thread(target=job, args=(name, method, model, label, note, scan), daemon=True).start(); return True


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, body, ctype="application/json", code=200):
        if not isinstance(body, bytes): body = (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/": return self.send((HERE / "inspect_app.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/api/state":
            methods = sorted(f.stem for f in (HERE / "methods").glob("*.py") if "_" not in f.stem)
            return self.send(dict(S, elapsed=round(time.time() - S["t0"], 1) if S["running"] else 0, scans=scans(), methods=methods, models={k: dict(name=v["name"], note=v["note"], present=(v["dir"] / "model.xml").exists()) for k, v in MODELS.items()}))
        if p == "/live.jpg":
            try: return self.send((ROOT / "outputs" / "live" / "latest.jpg").read_bytes(), "image/jpeg")
            except OSError: return self.send(b"", "image/jpeg", 503)
        if p.startswith("/scan/"):
            f = (SCANS / p[6:]).resolve()
            if SCANS.resolve() in f.parents and f.is_file(): return self.send(f.read_bytes(), {".jpg": "image/jpeg", ".png": "image/png", ".json": "application/json"}.get(f.suffix, "application/octet-stream"))
        self.send({"error": "not found"}, code=404)
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}"); model = b.get("model") if b.get("model") in MODELS else "r18"
        if self.path == "/api/stop": STOPF.parent.mkdir(parents=True, exist_ok=True); STOPF.write_text("stop"); S["log"] = (S["log"] + ["STOP sent: the arm holds its position"])[-10:]; return self.send({"ok": True})
        if self.path == "/api/scan":
            method = str(b.get("method", "leanlaw"))
            if not (HERE / "methods" / f"{method}.py").exists(): return self.send({"error": "unknown path"}, code=400)
            name = time.strftime(f"{method}_%m%d_%H%M%S"); label = b.get("label") if b.get("label") in ("good", "defect", "unknown") else "unknown"
            return self.send({"name": name}) if start(name, method, model, label, str(b.get("note", ""))[:200], True) else self.send({"error": "a scan is already running"}, code=409)
        if self.path == "/api/process":
            name = str(b.get("scan", ""))
            if not (SCANS / name / "sweep_states.npy").exists(): return self.send({"error": "unknown scan"}, code=400)
            return self.send({"name": name}) if start(name, "", model, "", "", False) else self.send({"error": "busy"}, code=409)
        self.send({"error": "not found"}, code=404)


if __name__ == "__main__":
    SCANS.mkdir(parents=True, exist_ok=True); print(f"http://127.0.0.1:{PORT}"); ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
