# One full scan into the next free scanN folder:  bash scan_next.sh outputs/scans/NAME [colour] [label]
rm -f outputs/live/STOP; n=$(( $(ls -d $1/scan* 2>/dev/null | wc -l) + 1 )); d=$1/scan$n; echo "scan $n"
.venv/Scripts/python.exe -u perception/robot/inspect_brick.py $d --go --hue ${2:-bleu} --label "${3:-}" 2>&1 | grep -v WARN | tail -8
.venv/Scripts/python.exe - "$d" 2>&1 <<'PY' | grep -v WARN
import cv2, numpy as np, json, sys, os
d = sys.argv[1] + "/"
if not os.path.exists(d + "sweep_states.npy"): sys.exit("no turn recorded")
n = [int(cv2.VideoCapture(d + f"sweep_{r}.mp4").get(7)) for r in ("1080", "720", "wrist")]; S = np.load(d + "sweep_states.npy"); L = json.load(open(d + "log.json"))
cap = cv2.VideoCapture(d + "sweep_wrist.mp4"); row = []
for i in np.linspace(0, n[2] - 2, 6).astype(int):
    cap.set(1, int(i)); row.append(cv2.resize(cap.read()[1], (320, 240)))
cv2.imwrite(d + "turn.jpg", np.hstack(row))
print(f"check: {np.hypot(*L['brick_mm'][:2]):.0f} mm from base, lens closest {L['lens_closest_mm']:.0f} mm, frames {n} states {len(S)}, {len(S)/(S[-1,0]-S[0,0]):.1f} frames/s")
PY
