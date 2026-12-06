"""Add to a 3D brick page the camera frames of the scan with the model's anomaly heat drawn on them, and a slider.

    python add_frames.py PAGE.html SCAN_DIR MAPS.npz --lo 0.45 --hi 0.6 [--step 3]
"""
import argparse, base64, sys
from pathlib import Path
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("page"); ap.add_argument("scan"); ap.add_argument("maps"); ap.add_argument("--lo", type=float); ap.add_argument("--hi", type=float); ap.add_argument("--step", type=int, default=3)
a = ap.parse_args(); M = np.load(a.maps, allow_pickle=True); at = {int(f): k for k, f in enumerate(M["frame"])}; S = np.load(Path(a.scan) / "sweep_states.npy")
cap = cv2.VideoCapture(str(Path(a.scan) / "sweep_wrist.mp4")); imgs, info = [], []; i = -1
while True:
    ok, f = cap.read(); i += 1
    if not ok: break
    if i % a.step or i not in at: continue
    m = M["maps"][at[i]].astype(np.float32); cx, cy, side, _ = M["geom"][at[i]]; n = int(round(side)); x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    big = cv2.resize(m, (n, n), interpolation=cv2.INTER_CUBIC); full = np.zeros(f.shape[:2], np.float32)
    xs, ys = max(x0, 0), max(y0, 0); xe, ye = min(x0 + n, 640), min(y0 + n, 480); full[ys:ye, xs:xe] = big[ys - y0:ye - y0, xs - x0:xe - x0]
    s = np.clip((full - a.lo) / (a.hi - a.lo), 0, 1); col = np.zeros_like(f); col[..., 2] = 255; col[..., 1] = (255 * (1 - s)).astype(np.uint8)      # yellow -> red
    al = (0.75 * np.clip(s * 3, 0, 1))[..., None]; h = (f * (1 - al) + col * al).astype(np.uint8); cv2.rectangle(h, (x0, y0), (x0 + n, y0 + n), (255, 255, 255), 1)
    imgs.append(base64.b64encode(cv2.imencode(".jpg", np.hstack([f, h]), [cv2.IMWRITE_JPEG_QUALITY, 70])[1]).decode()); info.append([i, round(float(S[i, 1]), 1), round(float(big.max()), 2)])
html = '''<div style="max-width:900px;margin:24px auto 40px;font:14px system-ui;color:#c9ced6">
<h3 style="color:#fff;font-size:16px;margin:0 0 6px">Images du scan et carte de chaleur du mod&egrave;le Anomalib</h3>
<div style="margin-bottom:8px">&Agrave; gauche l'image de la cam&eacute;ra, &agrave; droite la m&ecirc;me avec la chaleur du mod&egrave;le (jaune = un peu inhabituel, rouge = tr&egrave;s inhabituel ; m&ecirc;me &eacute;chelle que la brique 3D). Le carr&eacute; blanc est la zone que le mod&egrave;le regarde.</div>
<img id="fr" style="width:100%;border-radius:8px;display:block"><input id="sl" type="range" min="0" max="@N@" value="0" style="width:100%;margin-top:8px">
<div id="cap" style="margin-top:4px"></div></div>
<script>const FR=@FR@,INF=@INF@;const sl=document.getElementById("sl");function shw(){const k=+sl.value;document.getElementById("fr").src="data:image/jpeg;base64,"+FR[k];
document.getElementById("cap").textContent="image "+INF[k][0]+" \u2014 "+INF[k][1]+" s \u2014 chaleur la plus haute dans l'image : "+INF[k][2];}sl.oninput=shw;shw();</script>'''.replace('@N@', str(len(imgs) - 1)).replace('@FR@', str(imgs).replace("'", '"')).replace('@INF@', str(info))
p = Path(a.page); t = p.read_text(encoding="utf-8")
if "id=\"fr\"" in t: sys.exit("frames already in the page")
p.write_text(t.replace("</body>", html + "</body>"), encoding="utf-8"); print(len(imgs), "frames added,", round(p.stat().st_size / 1e6, 1), "MB")
