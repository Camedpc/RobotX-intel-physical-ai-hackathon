"""Edges, corners and face identities of the brick during the 360 inspection.

    python perception/scripts/inspect_360.py DATASET --episodes 16 17 --out outputs/inspect360

DATASET is the "360 inspecting" folder (lerobot_dataset/ and videos_per_episode/). Writes, per episode, an overlay
video, a JSON-lines file with one record per frame of the rotation, and a contact sheet.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from perception.inspect360 import Camera, track_episode  # noqa: E402
from perception.inspect360.model import EDGES  # noqa: E402
from perception.inspect360.render import draw  # noqa: E402


def load_states(dataset: Path) -> dict[int, np.ndarray]:
    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(dataset / "lerobot_dataset/data/*/*.parquet")))])
    return {int(e): np.stack(d.sort_values("frame_index")["observation.state"].values)
            for e, d in df.groupby("episode_index")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--episodes", type=int, nargs="*")
    ap.add_argument("--out", type=Path, default=Path("outputs/inspect360"))
    ap.add_argument("--focal-scale", type=float, default=1.0)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--self-calibrate", action="store_true",
                    help="find the wrist-roll axis from each episode instead of using the stored one")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    states = load_states(args.dataset)
    cam = Camera.wrist_640x480(focal_scale=args.focal_scale)
    vids = sorted(glob.glob(str(args.dataset / "videos_per_episode/episode_*/episode_*_wrist.mp4")))
    summary = []
    for v in vids:
        ep = int(Path(v).stem.split("_")[1])
        if args.episodes and ep not in args.episodes:
            continue
        results, fit = track_episode(v, states[ep], cam, prior=None if args.self_calibrate else "wrist",
                                     verbose=args.verbose)
        if not results:
            print(f"ep {ep:03d}: no rotation phase or no brick")
            continue
        ious = np.array([r.iou for r in results if r.seen])
        s = dict(episode=ep, frames=len(results), seen=int(len(ious)), fit_rms_px=round(fit.cost, 2),
                 iou_median=round(float(np.median(ious)), 3), iou_p10=round(float(np.percentile(ious, 10)), 3),
                 k_deg_per_unit=round(float(np.degrees(fit.k)), 3), lag_frames=fit.lag, axis=np.round(fit.axis, 3).tolist(),
                 point=np.round(fit.point, 1).tolist(), depth_mm=round(float(fit.t0[2]), 1),
                 roles={k: v for k, v in results[0].roles.items() if v != "cote"})
        summary.append(s)
        print(json.dumps(s))
        with open(args.out / f"episode_{ep:03d}.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(dict(
                    frame=r.frame, roll=round(r.roll, 2), seen=r.seen, overlap=None if np.isnan(r.iou) else round(r.iou, 3),
                    centre_mm=np.round(r.t, 1).tolist(), R=np.round(r.R, 4).tolist(),
                    corners=np.round(r.corners, 1).tolist(), visible_corners=r.visible_corners,
                    edges=[dict(id=e, corners=list(EDGES[e]), visible=e in r.visible_edges) for e in range(12)],
                    faces=[dict(name=n, role=r.roles[n], visible=n in r.visible_faces) for n in r.roles])) + "\n")
        if args.no_video:
            continue
        cap = cv2.VideoCapture(v)
        cap.set(cv2.CAP_PROP_POS_FRAMES, results[0].frame)
        vw = cv2.VideoWriter(str(args.out / f"episode_{ep:03d}_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
        tiles = []
        pick = set(np.linspace(0, len(results) - 1, 12).astype(int).tolist())
        for n, r in enumerate(results):
            ok, frame = cap.read()
            if not ok:
                break
            img = draw(frame, r)
            vw.write(img)
            if n in pick:
                tiles.append(img)
        vw.release()
        while len(tiles) < 12:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(args.out / f"episode_{ep:03d}_sheet.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in (0, 4, 8)]))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
