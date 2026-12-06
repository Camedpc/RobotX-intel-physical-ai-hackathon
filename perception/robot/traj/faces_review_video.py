r"""Review videos of what poses_any.py + unfold6.py found on recorded scans: every frame of the sweep, five views side by side.

    python faces_review_video.py OUT_DIR RESULT_ROOT SCAN_DIR [SCAN_DIR ...]
    -> OUT_DIR/NN_<colour>_<position>_<kind>_<capture>.mp4 (one per scan, in the order given), all_sequential.mp4 (all of them,
       a 1 s title card before each), index.html (plays the clips one after another)

RESULT_ROOT is searched (any depth) for a folder named like the scan that holds poses.npz (and flat_photo.png, flat.json,
poses.json when unfold6.py has run). Nothing is fitted here and poses_any.py is not imported: the poses are read and drawn.
The truth (colour, position, kind, note) is read from the manifest.csv found above the scan folder.

One 1920x1080 picture per frame of sweep_wrist.mp4, 15 pictures a second (the scan was recorded at 30: half speed):
  top left     the frame as recorded;
  top middle   the model on it, hidden lines removed: box edges yellow, those round the stud face magenta, studs cyan;
  top right    every face turned to the camera tinted in its own colour (same colours everywhere) and named, studs included;
  bottom left  the brick 3.3 times larger (cut round the coloured blob the fit used, so a model that left the brick shows), thin model lines;
  bottom right the unfolded map (flat_photo.png, the faces now turned to the camera framed in their colour), the numbers of the
               frame (fit, iou, edge_px, camera correction), truth against what the algorithm decided, and fit along the scan
               with the 0.90 line and a cursor.
A frame under fit 0.90 (unfold6.py does not use it) gets a red frame and "REJECTED"; a frame where the brick was not found
(fit 0: the pose is the uncorrected one from the joints) gets "NOT FOUND" and its model is drawn grey.
Video: H.264 through Windows Media Foundation when cv2 can open it, else mp4v.
"""
import csv, json, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "src"))
from perception.inspect360 import Camera
from perception.inspect360.model import BRICK, EDGES, FACE_CORNERS, FACE_NORMALS
W, H, SH, SR, SP = BRICK.width, BRICK.height, BRICK.stud_height, BRICK.stud_radius, BRICK.stud_pitch
C = BRICK.corners.astype(float); _a = np.linspace(0, 2 * np.pi, 16, endpoint=False); _ring = np.stack([np.cos(_a), np.sin(_a), np.zeros(16)], 1) * SR
STUDS = [(sx * SP / 2, sy * SP / 2) for sx in (-1, 1) for sy in (-1, 1)]
PTS = np.vstack([C] + [np.vstack([_ring + (x, y, H / 2 + SH), _ring + (x, y, H / 2)]) for x, y in STUDS])      # 8 corners, then per stud 16 top + 16 base points
EDGE_FACES = {e: [f for f, cs in FACE_CORNERS.items() if e[0] in cs and e[1] in cs] for e in EDGES}
COL = {"studs": (255, 0, 255), "hollow": (255, 255, 0), "A": (0, 0, 255), "B": (0, 200, 0), "C": (255, 120, 0), "D": (0, 165, 255)}      # BGR
FPS, MIN_FIT, ZW, ZH, ZK = 15, 0.90, 240, 180, 800 / 240
WHITE, GREY, RED, GREEN = (255, 255, 255), (150, 150, 150), (60, 60, 255), (90, 220, 90)


def facing(R, t): return {f: float((R @ np.array(n, float)) @ (R @ C[list(FACE_CORNERS[f])].mean(0) + t)) < 0 for f, n in FACE_NORMALS.items()}


def text(im, s, x, y, k=0.6, c=WHITE, th=1):
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2), (2, 0)): cv2.putText(im, s, (int(x) + dx, int(y) + dy), cv2.FONT_HERSHEY_SIMPLEX, k, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(im, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, k, c, th, cv2.LINE_AA)


def project(cam, R, t):
    """The model's points in pixels, None when part of it is behind the camera."""
    pc = PTS @ R.T + t; return None if (pc[:, 2] < 20).any() else cam.project(pc)


def wire(im, px, vis, k=1.0, off=(0, 0), th=1, grey=False):
    """The model with hidden lines removed (px from project(); picture = (px - off) * k). The box is convex: an edge shows
    when one of its two faces is turned to the camera. Studs: in front of the box when the stud face is turned to the camera,
    else only what sticks out past the box's outline."""
    q = (px - off) * k; I = lambda p: np.round(p * 4).astype(np.int32); lay = np.zeros(im.shape[:2], np.uint8)
    for s in range(4):
        r = q[8 + 32 * s:40 + 32 * s]
        if vis["studs"]: cv2.polylines(lay, [I(r[:16])], True, 255, th, cv2.LINE_AA, 2)
        cv2.polylines(lay, [I(cv2.convexHull(r.astype(np.float32)).reshape(-1, 2))], True, 255, th, cv2.LINE_AA, 2)
    if not vis["studs"]: cv2.fillConvexPoly(lay, I(cv2.convexHull(q[:8].astype(np.float32)).reshape(-1, 2)), 0, cv2.LINE_AA, 2)
    a = (lay.astype(np.float32) / 255)[..., None]; im[:] = (im * (1 - a) + np.array(GREY if grey else (255, 255, 0), np.float32) * a).astype(np.uint8)
    for e, fs in EDGE_FACES.items():
        if vis[fs[0]] or vis[fs[1]]: cv2.line(im, tuple(I(q[e[0]]).tolist()), tuple(I(q[e[1]]).tolist()), GREY if grey else (255, 0, 255) if "studs" in fs else (0, 255, 255), th, cv2.LINE_AA, 2)
    return im


def tint(im, px, vis):
    """Every face turned to the camera filled with its colour and named at its middle; the studs take the stud face's colour."""
    lay = im.copy(); I = lambda p: np.round(p).astype(np.int32); box = cv2.convexHull(px[:8].astype(np.float32)).reshape(-1, 2); names = []
    for f, cs in FACE_CORNERS.items():
        if not vis[f]: continue
        p = px[list(cs)]; cv2.fillConvexPoly(lay, I(p), COL[f], cv2.LINE_AA); names.append((f, p.mean(0), abs(cv2.contourArea(p.astype(np.float32)))))
    st = np.zeros(im.shape[:2], np.uint8)
    for s in range(4): cv2.fillConvexPoly(st, I(cv2.convexHull(px[8 + 32 * s:40 + 32 * s].astype(np.float32)).reshape(-1, 2)), 255)
    if not vis["studs"]: cv2.fillConvexPoly(st, I(box), 0)
    lay[st > 0] = COL["studs"]; im[:] = cv2.addWeighted(lay, 0.5, im, 0.5, 0)
    for f, cs in FACE_CORNERS.items():
        if vis[f]: cv2.polylines(im, [np.round(px[list(cs)] * 4).astype(np.int32)], True, COL[f], 1, cv2.LINE_AA, 2)
    for f, c, a in names:
        if a >= 250: k = 0.55 if a >= 1500 else 0.4; (tw, th), _ = cv2.getTextSize(f, cv2.FONT_HERSHEY_SIMPLEX, k, 1); text(im, f, c[0] - tw / 2, c[1] + th / 2, k, WHITE, 1)
    return im


def flat_panel(res, w=660, h=455):
    """The unfolded map with the faces named -> (picture, {face: rectangle in it}); a grey note when unfold6.py has not run."""
    im = np.full((h, w, 3), 24, np.uint8); rects = {}
    if not ((res / "flat_photo.png").exists() and (res / "flat.json").exists()): text(im, "no unfolded map (flat_photo.png missing)", 20, h // 2, 0.6, GREY); return im, rects
    ph = cv2.imread(str(res / "flat_photo.png")); J = json.load(open(res / "flat.json")); k = min(w / ph.shape[1], h / ph.shape[0]); ph = cv2.resize(ph, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    x0, y0 = (w - ph.shape[1]) // 2, (h - ph.shape[0]) // 2; im[y0:y0 + ph.shape[0], x0:x0 + ph.shape[1]] = ph
    for f, d in J["faces"].items():
        r = d["rect"]; a, b, c, e = int(x0 + r[0] * k), int(y0 + r[1] * k), int(x0 + r[2] * k), int(y0 + r[3] * k); rects[f] = (a, b, c, e); cv2.rectangle(im, (a, b), (c, e), (70, 70, 70), 1)
        text(im, f, a + 5, b + 17, 0.5, COL[f]); text(im, f"{d['views']} views" if d["views"] else "not seen", a + 5, e - 7, 0.4, WHITE if d["views"] else GREY)
    return im, rects


def truth(scan):
    """The manifest's row for this scan (dict; empty when there is no manifest above the scan folder)."""
    for p in Path(scan).resolve().parents:
        if (p / "manifest.csv").exists():
            for r in csv.DictReader(open(p / "manifest.csv", newline="", encoding="utf-8")):
                if r["capture"] == Path(scan).name: return r
    return {}


def writer(path, size=(1920, 1080)):
    """-> (cv2.VideoWriter, name of the codec): H.264 by Media Foundation, else mp4v."""
    w = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), FPS, size)
    if w.isOpened(): return w, "H.264 (avc1, Media Foundation)"
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size), "mp4v"


def card(lines):
    im = np.full((1080, 1920, 3), 18, np.uint8)
    for n, (s, k, c) in enumerate(lines): (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, k, 2); text(im, s, 960 - tw / 2, 420 + 90 * n, k, c, 2)
    return im


def frames_of(scan, res, title):
    """Yield the review pictures of one scan (1920x1080 BGR), one per frame of the sweep."""
    cam = Camera.wrist_640x480(); D = np.load(res / "poses.npz", allow_pickle=True); lie = str(D["lie"]); fit, iou, edge, shift, cen = D["fit"], D["iou"], D["edge_px"], D["shift"], D["centre"]; n = len(fit)
    T = truth(scan); P = json.load(open(res / "poses.json")) if (res / "poses.json").exists() else {}; flat, rects = flat_panel(res); same = T.get("position", "?") == lie
    plot = np.full((150, 1120, 3), 24, np.uint8); X = lambda i: 40 + i * 1060 / max(n - 1, 1); Y = lambda v: 135 - 120 * (np.clip(v, 0.5, 1.0) - 0.5) / 0.5
    for i in range(n): cv2.line(plot, (int(X(i)), 135), (int(X(i)), int(Y(fit[i]))), (70, 150, 70) if fit[i] >= MIN_FIT else (60, 60, 200), max(int(1060 / n), 1))
    cv2.line(plot, (40, int(Y(MIN_FIT))), (1100, int(Y(MIN_FIT))), WHITE, 1); text(plot, "fit per frame (0.5 to 1), line at 0.90, red = rejected", 44, 14, 0.45, GREY); text(plot, "0", 36, 148, 0.4, GREY); text(plot, str(n - 1), 1080, 148, 0.4, GREY)
    cap = cv2.VideoCapture(str(Path(scan) / "sweep_wrist.mp4"))
    for i in range(n):
        ok, raw = cap.read()
        if not ok: break
        R, t = D["R"][i], D["t"][i]; px = project(cam, R, t); vis = facing(R, t); found = fit[i] > 0; good = fit[i] >= MIN_FIT; out = np.full((1080, 1920, 3), 24, np.uint8)
        a, b = raw.copy(), raw.copy()
        if px is not None: wire(a, px, vis, grey=not found); tint(b, px, vis)
        out[:480, :640], out[:480, 640:1280], out[:480, 1280:] = raw, a, b
        for x, s in ((0, "frame as recorded"), (640, "model, hidden lines removed"), (1280, "faces turned to the camera")): text(out, s, x + 8, 22, 0.55)
        c = cen[i] if cen[i][0] >= 0 else (px[:8].mean(0) if px is not None else np.array([320.0, 240.0])); x0 = int(np.clip(c[0] - ZW / 2, 0, 640 - ZW)); y0 = int(np.clip(c[1] - ZH / 2, 0, 480 - ZH))
        z = cv2.resize(raw[y0:y0 + ZH, x0:x0 + ZW], (800, 600), interpolation=cv2.INTER_CUBIC)
        if px is not None: wire(z, px + 0.5, vis, ZK, (x0, y0), 1, grey=not found)
        out[480:, :800] = z; text(out, f"x{ZK:.1f}, cut round the coloured blob", 8, 502, 0.55); cv2.rectangle(out, (640 + x0, y0), (640 + x0 + ZW, y0 + ZH), WHITE, 1)
        fl = flat.copy()
        for f, r in rects.items():
            if vis[f] and px is not None: cv2.rectangle(fl, r[:2], r[2:], COL[f], 3)
        out[480:935, 800:1460] = fl; out[930:, 800:] = plot; cv2.line(out, (800 + int(X(i)), 932), (800 + int(X(i)), 1078), WHITE, 1)
        x, y = 1475, 510; text(out, title, x, y, 0.62, WHITE, 2); y += 34
        text(out, f"truth: {T.get('colour', '?')} / {T.get('position', '?')} / {T.get('kind', '?')}", x, y, 0.62); y += 30
        text(out, f"algorithm: {lie}" + ("  (agrees)" if same else "  (WRONG LIE)"), x, y, 0.62, GREEN if same else RED, 2); y += 30
        if P.get("scores"): text(out, "  ".join(f"{k.replace('studs_', '').replace('side_flipped', 'flip')} {v:.3f}" for k, v in P["scores"].items()), x, y, 0.45, GREY); y += 24
        for s in [T.get("note", "")[j:j + 48] for j in range(0, min(len(T.get("note", "")), 96), 48)]: text(out, s, x, y, 0.45, GREY); y += 22
        y = 690; text(out, f"frame {i:3d} / {n - 1}", x, y, 0.9, WHITE, 2); y += 44
        text(out, f"fit  {fit[i]:.3f}", x, y, 0.9, GREEN if good else RED, 2); y += 38
        text(out, f"iou  {iou[i]:.3f}", x, y, 0.7); y += 30
        text(out, f"inner edges off by {edge[i]:.1f} px" if np.isfinite(edge[i]) else "inner edges: none found", x, y, 0.6, WHITE if np.isfinite(edge[i]) and edge[i] <= 2.5 else (0, 190, 255)); y += 28
        text(out, f"camera turned {shift[i][0]:.1f} deg, dist {shift[i][1]:+.0f} %, brick {shift[i][2]:.1f} deg", x, y, 0.45, GREY); y += 26
        text(out, "visible: " + " ".join(f for f in FACE_CORNERS if vis[f]), x, y, 0.5, GREY); y += 40
        if not good:
            text(out, "REJECTED (fit < 0.90)" if found else "NOT FOUND (no fit)", x, y, 0.9, RED, 2); cv2.rectangle(out, (2, 2), (1917, 1077), RED, 5); text(out, "REJECTED" if found else "NOT FOUND", 650, 468, 0.8, RED, 2)
        yield out
    cap.release()


def main(out, root, scans):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); allw, codec = writer(out / "all_sequential.mp4"); clips = []
    for k, scan in enumerate(map(Path, scans), 1):
        res = next((p.parent for p in sorted(Path(root).rglob("poses.npz")) if p.parent.name == scan.name), None)
        if res is None: print(f"{scan.name}: no poses.npz under {root}, skipped"); continue
        T = truth(scan); D = np.load(res / "poses.npz", allow_pickle=True); lie = str(D["lie"]); fit = D["fit"]; name = f"{k:02d}_{T.get('colour', 'x')}_{T.get('position', 'x')}_{T.get('kind', 'x')}_{scan.name}.mp4"
        title = f"{k:02d}  {scan.name}"; w, _ = writer(out / name)
        c = card([(f"{k:02d}   {scan.name}", 2.0, WHITE), (f"truth: {T.get('colour', '?')}, {T.get('position', '?')}, {T.get('kind', '?')}", 1.5, WHITE), (f"algorithm says: {lie}", 1.5, GREEN if T.get("position") == lie else RED),
                  (f"fit >= 0.90 in {int((fit >= MIN_FIT).sum())} of {len(fit)} frames, median {np.median(fit):.3f}", 1.2, GREY), (T.get("note", "")[:90], 0.9, GREY)])
        for _ in range(FPS): allw.write(c)
        for im in frames_of(scan, res, title): w.write(im); allw.write(im)
        w.release(); clips.append(name); print(f"{name}: lie {lie} (truth {T.get('position', '?')}), {int((fit >= MIN_FIT).sum())}/{len(fit)} frames at fit >= 0.90, {int((fit == 0).sum())} not found", flush=True)
    allw.release()
    (out / "index.html").write_text("""<!doctype html><meta charset="utf-8"><title>Brick faces review</title>
<style>body{margin:0;background:#111;color:#ddd;font:15px sans-serif}video{width:100%%;max-height:88vh;background:#000;display:block}#l{padding:6px 10px}a{color:#8cf;margin-right:14px;cursor:pointer;white-space:nowrap;display:inline-block}a.on{color:#fff;font-weight:bold}</style>
<video id="v" controls autoplay muted></video><div id="l"></div>
<script>
const clips = %s; const v = document.getElementById("v"), l = document.getElementById("l"); let k = 0;
function play(i) { k = (i + clips.length) %% clips.length; v.src = clips[k]; v.play(); [...l.children].forEach((a, j) => a.className = j == k ? "on" : ""); }
clips.forEach((c, i) => { const a = document.createElement("a"); a.textContent = c.replace(".mp4", ""); a.onclick = () => play(i); l.appendChild(a); });
v.onended = () => play(k + 1); document.onkeydown = e => { if (e.key == "n") play(k + 1); if (e.key == "p") play(k - 1); if (e.key == ",") { v.pause(); v.currentTime -= 1 / %d; } if (e.key == ".") { v.pause(); v.currentTime += 1 / %d; } };
play(0);
</script>
<div id="h" style="padding:0 10px 8px;color:#888">n / p: next / previous clip &nbsp; , / . : one frame back / forward &nbsp; space: pause</div>
""" % (json.dumps(clips), FPS, FPS), encoding="utf-8")
    print(f"codec: {codec}; {len(clips)} clips, all_sequential.mp4 and index.html in {out}")


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3:])
