"""Draw the result on a frame."""
from __future__ import annotations

import cv2
import numpy as np

from .model import EDGES, FACE_CORNERS

# One fixed colour per physical face (BGR), so a face is recognisable all video long.
FACE_COLOURS = {"studs": (0, 200, 0), "hollow": (200, 0, 200), "A": (0, 140, 255), "B": (255, 160, 0),
                "C": (0, 220, 255), "D": (60, 60, 255)}
ROLE_LABEL = {"dessus": "DESSUS", "dessous": "DESSOUS", "cote": "cote"}


def draw(frame: np.ndarray, r, alpha: float = 0.28) -> np.ndarray:
    out = frame.copy()
    tint = frame.copy()
    c = r.corners
    for f in r.visible_faces:
        cv2.fillConvexPoly(tint, np.round(c[list(FACE_CORNERS[f])]).astype(np.int32), FACE_COLOURS[f], cv2.LINE_AA)
    out = cv2.addWeighted(tint, alpha, out, 1 - alpha, 0)
    for e, (i, j) in enumerate(EDGES):
        p, q = tuple(np.round(c[i]).astype(int)), tuple(np.round(c[j]).astype(int))
        if e in r.visible_edges:
            cv2.line(out, p, q, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.line(out, p, q, (90, 90, 90), 1, cv2.LINE_AA)
    for i in range(8):
        p = tuple(np.round(c[i]).astype(int))
        if i in r.visible_corners:
            cv2.circle(out, p, 4, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(out, str(i), (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, str(i), (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.circle(out, p, 2, (90, 90, 90), -1, cv2.LINE_AA)
    for f in r.visible_faces:
        m = c[list(FACE_CORNERS[f])].mean(0)
        role = r.roles.get(f, "cote")
        txt = f"{ROLE_LABEL[role]} {f}" if role == "cote" else f"{ROLE_LABEL[role]} ({f})"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        org = (int(m[0] - tw / 2), int(m[1] + th / 2))
        cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.42, FACE_COLOURS[f], 1, cv2.LINE_AA)
    info = f"frame {r.frame}  roll {r.roll:+.0f}  overlap {r.iou:.2f}" if r.seen else f"frame {r.frame}  roll {r.roll:+.0f}  (predicted)"
    cv2.putText(out, info, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, info, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out
