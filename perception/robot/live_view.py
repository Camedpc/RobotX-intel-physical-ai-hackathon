"""Live view in the browser: the wrist camera with the brick finder's detections.

    python live_view.py            then open http://localhost:8765

While no other script runs, this process reads the camera and the arm itself and shows what the finder sees. When a
script (inspect_brick.py, scan_record.py ...) starts, it takes the camera and the arm, and this page shows the frames
that script publishes, with the stage it is in.
"""
import sys, time, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from armlib import *
from wrist_finder import WristFinder, draw
PORT = 8765
PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>Wrist camera - brick finder</title>
<style>body{margin:0;background:#16181c;color:#e6e6e6;font:15px system-ui,sans-serif;display:flex;flex-direction:column;align-items:center}
h1{font-size:17px;font-weight:600;margin:14px 0 6px}img{width:min(96vw,960px);border-radius:6px;background:#000}
#s{font:700 22px system-ui;color:#fff;background:#c62828;border:0;border-radius:8px;padding:16px 44px;margin:6px 0 12px;cursor:pointer}#s:active{background:#8e0000}
p{color:#9aa0a6;margin:8px 0;max-width:900px;text-align:center}b{color:#e6e6e6}</style></head><body>
<h1>Wrist camera &mdash; brick finder</h1><button id="s" onclick="fetch('/stop',{method:'POST'}).then(()=>{this.textContent='STOP SENT - the arm holds its position'})">ARR&Ecirc;T D'URGENCE</button><img src="/stream" alt="live wrist camera view">
<p><b>Green</b>: bricks &nbsp; <b>thick green + yellow cross</b>: the brick being targeted &nbsp; <b>magenta</b>: plates.
Labels: hue (h) and size relative to a 2x2 brick's top face (x). The bottom line says what the robot is doing.</p></body></html>"""
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        if self.path == '/stop': STOPF.write_text('stop')
        self.send_response(204); self.end_headers()
    def do_GET(self):
        if self.path != "/stream":
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(PAGE); return
        self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
        last = None
        try:
            while True:
                try:
                    f = LIVE / "latest.jpg"; m = f.stat().st_mtime_ns
                    if m != last:
                        data = f.read_bytes(); last = m
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                except (FileNotFoundError, PermissionError): pass
                time.sleep(0.04)
        except (BrokenPipeError, ConnectionError, OSError): pass
threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever, daemon=True).start()
print(f"live view on http://localhost:{PORT}", flush=True)
fd = WristFinder(); arm = cap = None
while True:
    if BUSY.exists():                       # a script is working: let go, it publishes its own frames
        if cap is not None: cap.release(); cap = None
        if arm is not None: arm.ph.closePort(); arm = None
        time.sleep(0.2); continue
    try:
        if arm is None: arm = Arm(claim_devices=False)
        if cap is None:
            cap = cv2.VideoCapture(5, cv2.CAP_DSHOW); cap.set(3, 640); cap.set(4, 480)
        ok, f = cap.read()
        if not ok: cap.release(); cap = None; time.sleep(0.5); continue
        q = arm.q(); T = cam_pose(q); d = cam_depth(T); cands = fd.find(f, d)
        publish(draw(f, cands), f"idle - camera {0 if d is None else d*1000:.0f} mm from the table, fingertips {geom(q)[2][2]*1000:.0f} mm up, {sum(c.kind == 'cube' for c in cands)} brick(s) seen")
    except (SystemExit, Exception) as e:    # device taken away mid-read: drop both and try again
        if cap is not None: cap.release(); cap = None
        try:
            if arm is not None: arm.ph.closePort()
        except Exception: pass
        arm = None; time.sleep(0.5)
