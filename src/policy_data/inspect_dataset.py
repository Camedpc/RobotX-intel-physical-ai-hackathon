"""Check a LeRobot v3 dataset from Physical AI Studio before cleaning it.

Writes, into OUT:
  report.csv          one row per episode: length, idle start/end, pauses, joint jumps, how far the
                      first/last pose is from the usual rest pose, repeated camera frames, and flags
  sheet_NNN.jpg       contact sheets: 5 moments (start, 25 %, 50 %, 75 %, end) of overhead + wrist
                      per episode, 10 episodes per sheet - look at these before dropping anything
and prints a suggested `--drop` list for clean_dataset.py.

Flags (heuristics, confirm on the sheets):
  starts_mid_motion   first pose far from the rest pose (recording started late)
  ends_away_from_rest last pose far from the rest pose (recording stopped early)
  cut_off             arm still moving fast over the last frames (recording stopped mid-motion)
  long_pause          a pause inside the episode longer than --long-pause seconds

    python inspect_dataset.py DATASET OUT
"""

import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from clean_dataset import files

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
POSE = [0, 1, 2, 3]  # joints compared with the rest pose: gripper and wrist roll vary legitimately


def still_runs(still: np.ndarray, lo: int, hi: int) -> list[int]:
    """Lengths of runs of still frames between lo and hi."""
    runs, n = [], 0
    for s in still[lo:hi]:
        if s:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    return runs + ([n] if n else [])


def camera_signals(root: Path, episodes: pd.DataFrame, key: str, fps: int) -> dict[int, np.ndarray]:
    """Per episode: mean absolute grey-level change to the previous frame (0 = repeated frame)."""
    diffs = {}
    for fi, path in enumerate(files(root / "videos" / key, "*/*.mp4")):
        d, prev = [], None
        with av.open(str(path)) as c:
            for frame in c.decode(video=0):
                g = cv2.resize(frame.to_ndarray(format="gray"), (160, 120)).astype(np.float32)
                d.append(np.nan if prev is None else float(np.abs(g - prev).mean()))
                prev = g
        diffs[fi] = np.array(d)
    out = {}
    for _, ep in episodes.iterrows():
        start = round(ep[f"videos/{key}/from_timestamp"] * fps)
        out[int(ep["episode_index"])] = diffs[int(ep[f"videos/{key}/file_index"])][start:start + int(ep["length"])]
    return out


def contact_sheets(root: Path, episodes: pd.DataFrame, fps: int, out: Path, cams: list[str]) -> None:
    rows = []
    for _, ep in episodes.iterrows():
        n = int(ep["length"])
        tiles = []
        for key in cams:
            fi, start = int(ep[f"videos/{key}/file_index"]), round(ep[f"videos/{key}/from_timestamp"] * fps)
            want = {start + int(f) for f in np.linspace(0, n - 1, 5)}
            path = files(root / "videos" / key, "*/*.mp4")[fi]
            got = {}
            with av.open(str(path)) as c:
                stream = c.streams.video[0]
                c.seek(int((start / fps) / stream.time_base), stream=stream)
                for frame in c.decode(stream):
                    k = round(float(frame.pts * stream.time_base) * fps)
                    if k in want:
                        got[k] = cv2.resize(frame.to_ndarray(format="bgr24"), (200, 150))
                    if k >= max(want):
                        break
            tiles.append([got.get(k, np.zeros((150, 200, 3), np.uint8)) for k in sorted(want)])
        row = np.hstack([t for moment in zip(*tiles) for t in moment])
        cv2.putText(row, f"ep{int(ep['episode_index'])} {n / fps:.1f}s", (4, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)
        rows.append(row)
    for i in range(0, len(rows), 10):
        cv2.imwrite(str(out / f"sheet_{i:03d}.jpg"), np.vstack(rows[i:i + 10]), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--still", type=float, default=0.3, help="max per-frame joint change (deg) that counts as still")
    p.add_argument("--pose-tol", type=float, default=30, help="deg from the rest pose that flags a start/end")
    p.add_argument("--cut-speed", type=float, default=2.3,
                   help="mean arm speed (deg/frame) over the last 10 frames that flags cut_off")
    p.add_argument("--long-pause", type=float, default=1.0, help="seconds of pause inside an episode that flags it")
    p.add_argument("--no-sheets", action="store_true", help="skip the contact sheets (faster)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    info = json.loads((args.dataset / "meta" / "info.json").read_text())
    fps = info["fps"]
    data = pa.concat_tables(pq.read_table(f) for f in files(args.dataset / "data", "*/*.parquet")).to_pandas()
    episodes = pa.concat_tables(pq.read_table(f) for f in files(args.dataset / "meta" / "episodes", "*/*.parquet"))
    episodes = episodes.to_pandas().sort_values("episode_index")
    video_keys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    colour = [k for k in video_keys if "depth" not in k]

    per_ep = {int(e): g for e, g in data.groupby("episode_index")}
    starts = np.stack([np.stack(g["observation.state"].values)[0] for g in per_ep.values()])
    ends = np.stack([np.stack(g["observation.state"].values)[-1] for g in per_ep.values()])
    rest = np.median(np.vstack([starts, ends]), axis=0)  # most episodes start and end at rest
    repeats = {k: camera_signals(args.dataset, episodes, k, fps) for k in colour}

    rows = []
    for e, g in per_ep.items():
        a, s = np.stack(g["action"].values), np.stack(g["observation.state"].values)
        da, ds = np.abs(np.diff(a, axis=0)), np.abs(np.diff(s, axis=0))
        moving = np.where((da.max(1) > args.still) | (ds.max(1) > args.still))[0]
        head = int(moving[0]) if len(moving) else len(g)
        tail = int(len(g) - 2 - moving[-1]) if len(moving) else 0
        still = np.r_[False, (da.max(1) < args.still) & (ds.max(1) < args.still)]
        pauses = [r for r in still_runs(still, head + 1, len(g) - tail - 1) if r >= 6]
        start_dev = float(np.abs(s[0, POSE] - rest[POSE]).max())
        end_dev = float(np.abs(s[-1, POSE] - rest[POSE]).max())
        jump = da.max(0)
        row = {
            "episode": e, "task": g["task_index"].iloc[0], "frames": len(g), "seconds": round(len(g) / fps, 1),
            "idle_start_s": round(head / fps, 1), "idle_end_s": round(tail / fps, 1),
            "pauses": len(pauses), "pause_s": round(sum(pauses) / fps, 1),
            "longest_pause_s": round(max(pauses, default=0) / fps, 1),
            "max_jump_deg": round(float(jump.max()), 1), "max_jump_joint": JOINTS[int(jump.argmax())],
            "start_from_rest_deg": round(start_dev), "end_from_rest_deg": round(end_dev),
        }
        for k in colour:
            row[f"repeated_{k.split('.')[-1]}"] = int((repeats[k][e] < 0.05).sum())
        flags = []
        if start_dev > args.pose_tol:
            flags.append("starts_mid_motion")
        if end_dev > args.pose_tol:
            flags.append("ends_away_from_rest")
        if ds[-10:, :5].max(1).mean() > args.cut_speed:  # arm joints; finished episodes settle at rest
            flags.append("cut_off")
        if row["longest_pause_s"] > args.long_pause:
            flags.append("long_pause")
        if jump.max() > 100:
            flags.append(f"wrap_{JOINTS[int(jump.argmax())]}")  # e.g. leader wrist roll past its end
        row["flags"] = " ".join(flags)
        rows.append(row)
    report = pd.DataFrame(rows)
    report.to_csv(args.out / "report.csv", index=False)

    pd.set_option("display.width", 220)
    print(report[["episode", "seconds", "idle_start_s", "idle_end_s", "pause_s", "longest_pause_s",
                  "start_from_rest_deg", "end_from_rest_deg", "flags"]].to_string(index=False))
    bad = report[report["flags"].str.contains("starts_mid_motion|ends_away_from_rest|cut_off")].episode.tolist()
    print(f"\n{len(report)} episodes, {report.frames.sum()} frames, {report.pause_s.sum():.0f} s in pauses")
    print(f"rest pose: {np.round(rest[:5]).tolist()}")
    print(f"suggested: --drop {' '.join(map(str, bad))}   (check them on the contact sheets first)")
    if not args.no_sheets:
        contact_sheets(args.dataset, episodes, fps, args.out, [k for k in ("observation.images.overhead",
                                                                          "observation.images.wrist") if k in colour])
        print(f"contact sheets in {args.out}")


if __name__ == "__main__":
    main()
