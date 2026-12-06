r"""Dataset collection page for the operator: put a brick down, press Capture, tick the task.

    .venv\Scripts\python.exe perception\robot\traj\dataset_app.py       then open http://127.0.0.1:8797

A capture = find the brick in the drop zone whatever its colour (inspect_brick.py --hue any), turn the camera round it
(run_method.py collect --go), park the arm (park.py). Everything is kept under outputs/dataset/:
  captures/cap_YYYYMMDD_HHMMSS/   place/, sweep_wrist.mp4, sweep_1080.mp4, sweep_states.npy, plan.json, sheet.jpg, meta.json
  events.jsonl                     one line per thing that happened, with its time: tick, untick, select, capture_start,
                                   capture_end, capture_failed, stop. Never rewritten: the record to re-attribute captures from.
  state.json                       the ticks as they stand now (task -> done, time of the last change)
A capture is not tied to a task: meta.json only notes which task was highlighted when Capture was pressed.
"""
import json, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; DATA = ROOT / "outputs" / "dataset"; CAPS = DATA / "captures"; PORT = 8797
STOPF = ROOT / "outputs" / "live" / "STOP"; METHOD = "collect"
COLOURS = [("blue", 104), ("red", 176), ("beige", 24), ("green", 79)]
POSES = [("studs_up", "Studs up", "standing on its base, studs pointing up"), ("studs_down", "Studs down", "upside down, studs on the table"), ("side", "On its side", "lying on one of its four side walls")]
ITEMS = [(f"good-{n}", f"Good {n}", "No tape. Move the brick a few centimetres and turn it a little compared with the last capture.") for n in range(1, 6)] + [
    ("defect-1", "Tape 1", "Stick a piece of black tape (about 1 cm) on the face that points up."),
    ("defect-2", "Tape 2", "Move the tape to a side wall (a face that points sideways)."),
    ("defect-3", "Tape 3", "Move the tape so that it folds over an edge, covering part of two faces.")]
TASKS = [dict(id=f"{c}-{p}-{i}", colour=c, pose=p, pose_name=pn, pose_how=ph, item=i, item_name=inm, how=ih, defect=i.startswith("defect")) for c, _ in COLOURS for p, pn, ph in POSES for i, inm, ih in ITEMS]
S = dict(running=False, step="", name="", log=[], error="", t0=0.0, last=None); LOCK = threading.Lock(); ELOCK = threading.Lock()
now = lambda: time.strftime("%Y-%m-%dT%H:%M:%S")


def event(kind, **kw):
    with ELOCK:
        with open(DATA / "events.jsonl", "a", encoding="utf8") as f: f.write(json.dumps(dict(time=now(), unix=round(time.time(), 2), type=kind, **kw)) + "\n")


def ticks(): return json.load(open(DATA / "state.json")) if (DATA / "state.json").exists() else {}


def colour_of(hue):
    if hue is None: return None
    d = lambda a, b: min(abs(a - b), 180 - abs(a - b)); return min(COLOURS, key=lambda c: d(hue, c[1]))[0]


def run(cmd, step):
    S["step"] = step; p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(ROOT)); last = ""
    for line in p.stdout:
        if line.strip():
            last = line.strip(); S["log"] = (S["log"] + [last])[-10:]
            if last.startswith("2. above the brick"): S["step"] = "Recording: the camera turns round the brick"
            if "frames recorded" in last: S["step"] = "Moving the arm back to rest"
    if p.wait() != 0: raise RuntimeError(last or step + " failed")


def sheet(out):
    import cv2, numpy as np
    rows = np.load(out / "sweep_states.npy"); pick = set(np.linspace(0, len(rows) - 1, 8).astype(int).tolist()); cap = cv2.VideoCapture(str(out / "sweep_wrist.mp4")); tiles = []
    for i in range(len(rows)):
        ok, f = cap.read()
        if not ok: break
        if i in pick: tiles.append(cv2.resize(f, (240, 180)))
    while len(tiles) < 8: tiles.append(np.zeros((180, 240, 3), np.uint8))
    cv2.imwrite(str(out / "sheet.jpg"), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])); return len(rows)


def job(name, task):
    out = CAPS / name; meta = dict(capture=name, start=now(), start_unix=round(time.time(), 2), task_highlighted=task, method=METHOD, status="running"); py = [sys.executable, "-u"]
    def save(): json.dump(meta, open(out / "meta.json", "w"), indent=1)
    out.mkdir(parents=True, exist_ok=True); save(); event("capture_start", capture=name, task_highlighted=task)
    try:
        try: run(py + [str(HERE.parent / "inspect_brick.py"), str(out / "place"), "--go", "--no-sweep", "--hue", "any", "--wind", "minus", "--then", METHOD, str(out)], "Looking for the brick")
        finally:
            if (out / "place" / "log.json").exists(): log = json.load(open(out / "place" / "log.json")); meta.update(hue=log.get("hue"), colour_seen=colour_of(log.get("hue")), brick_mm=log.get("brick_mm"))
            if (out / "sweep_states.npy").exists(): meta.update(frames=sheet(out), status="recorded")
        meta["status"] = "ok"
    except Exception as e:
        S["error"] = str(e); meta.update(status="failed" if meta["status"] != "recorded" else "recorded, arm not parked", error=str(e))
    finally:
        meta.update(end=now(), end_unix=round(time.time(), 2)); save(); event("capture_end" if meta["status"] == "ok" else "capture_failed", capture=name, task_highlighted=task, status=meta["status"], colour_seen=meta.get("colour_seen"), error=meta.get("error"))
        S["last"] = meta; S["running"] = False; S["step"] = ""


def captures():
    out = []
    for d in sorted(CAPS.glob("cap_*"), reverse=True)[:40]:
        try: out.append(json.load(open(d / "meta.json")))
        except Exception: pass
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, body, ctype="application/json", code=200):
        if not isinstance(body, bytes): body = (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/": return self.send((HERE / "dataset_app.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/api/tasks": return self.send(dict(tasks=TASKS, colours=[c for c, _ in COLOURS], poses=[dict(id=a, name=b, how=c) for a, b, c in POSES]))
        if p == "/api/state": return self.send(dict(S, elapsed=round(time.time() - S["t0"], 1) if S["running"] else 0, ticks=ticks(), captures=captures()))
        if p == "/live.jpg":
            try: return self.send((ROOT / "outputs" / "live" / "latest.jpg").read_bytes(), "image/jpeg")
            except OSError: return self.send(b"", "image/jpeg", 503)
        if p.startswith("/cap/"):
            f = (CAPS / p[5:]).resolve()
            if CAPS.resolve() in f.parents and f.is_file() and f.suffix == ".jpg": return self.send(f.read_bytes(), "image/jpeg")
        self.send({"error": "not found"}, code=404)
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}"); task = b.get("task") if b.get("task") in {t["id"] for t in TASKS} else None
        if self.path == "/api/stop": STOPF.parent.mkdir(parents=True, exist_ok=True); STOPF.write_text("stop"); event("stop", capture=S["name"] if S["running"] else None); return self.send({"ok": True})
        if self.path == "/api/select": event("select", task=task); return self.send({"ok": True})
        if self.path == "/api/tick":
            if not task: return self.send({"error": "unknown task"}, code=400)
            with ELOCK:
                t = ticks(); t[task] = dict(done=bool(b.get("done")), at=now()); json.dump(t, open(DATA / "state.json", "w"), indent=1)
            event("tick" if b.get("done") else "untick", task=task, last_capture=(S["last"] or {}).get("capture")); return self.send({"ok": True})
        if self.path == "/api/capture":
            with LOCK:
                if S["running"]: return self.send({"error": "a capture is already running"}, code=409)
                name = time.strftime("cap_%Y%m%d_%H%M%S"); S.update(running=True, step="Starting", name=name, log=[], error="", t0=time.time())
            threading.Thread(target=job, args=(name, task), daemon=True).start(); return self.send({"name": name})
        self.send({"error": "not found"}, code=404)


if __name__ == "__main__":
    CAPS.mkdir(parents=True, exist_ok=True); event("app_start"); print(f"http://127.0.0.1:{PORT}"); ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
