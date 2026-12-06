r"""One three-point inspection scan of the brick under the wrist: find it, place the wrist above it, run the path.

    python scan3.py NAME [--label defect] [--note "black tape on a wall"] [--hue bleu]

Writes outputs/scans3/NAME/ (place/ = the placing pictures and log, then sweep_wrist.mp4, sweep_1080.mp4,
sweep_states.npy, plan.json, sheet.jpg) and adds a line to outputs/scans3/manifest.json.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np
here = Path(__file__).parent; ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--label", default="defect"); ap.add_argument("--note", default=""); ap.add_argument("--hue", default="104")
a = ap.parse_args(); root = here.parents[1] / "outputs" / "scans3"; out = root / a.name
if (out / "sweep_wrist.mp4").exists(): sys.exit(f"{out} already holds a scan; choose another name")
out.mkdir(parents=True, exist_ok=True); t0 = time.time()
for cmd in ([str(here / "inspect_brick.py"), str(out / "place"), "--go", "--no-sweep", "--hue", a.hue, "--label", a.label], [str(here / "three_points.py"), str(out), "--from", str(out / "place"), "--triangle", "0", "--tri-lean", "15", "--go"]):
    r = subprocess.run([sys.executable] + cmd, capture_output=True, text=True); print("\n".join(r.stdout.strip().splitlines()[-4:]))
    if r.returncode != 0 and not (cmd[0].endswith("three_points.py") and (out / "sweep_states.npy").exists() and "frames recorded" in r.stdout):
        sys.exit("FAILED: " + (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else str(r.returncode)))
rows = np.load(out / "sweep_states.npy"); P = json.load(open(out / "plan.json")); pick = set(np.linspace(0, len(rows) - 1, 16).astype(int).tolist()); cap = cv2.VideoCapture(str(out / "sweep_wrist.mp4")); tiles = []
for i in range(len(rows)):
    ok, f = cap.read()
    if not ok: break
    if i in pick:
        t = rows[i, 1]; f = cv2.resize(f, (320, 240)); cv2.rectangle(f, (0, 0), (320, 18), (30, 30, 30), -1)
        cv2.putText(f, f"{t:.1f} s  point {1 + (t >= P['cut_s'][0]) + (t >= P['cut_s'][1])}", (4, 13), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(f)
while len(tiles) < 16: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(out / "sheet.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 16, 4)]))
mf = root / "manifest.json"; m = json.load(open(mf)) if mf.exists() else {"scans": []}
m["scans"] = [s for s in m["scans"] if s["scan"] != a.name] + [dict(scan=a.name, label=a.label, note=a.note, frames=len(rows), brick_mm=P["brick_mm"][:2], lens_min_mm=P.get("lens_min_mm"), wall_worst_deg=min(P["wall"]), time=time.strftime("%Y-%m-%d %H:%M:%S"))]
json.dump(m, open(mf, "w"), indent=1); print(f"scan {a.name} ({a.label}) done in {time.time() - t0:.0f} s -> {out}")
