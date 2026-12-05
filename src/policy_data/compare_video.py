"""Side-by-side MP4 of what clean_dataset.py changed: original vs cleaned episodes, then dropped ones.

Each shown episode plays the original on the left (frames that were cut are tinted red, with the
reason) and the cleaned episode on the right, with a joint-speed plot and a kept/cut timeline.
Pass the same --drop / --max-pause / --still / --head-keep / --tail-keep as for clean_dataset.py.

    python compare_video.py RAW CLEAN OUT.mp4 --drop 6 70 --max-pause 3
    python compare_video.py RAW CLEAN OUT.mp4 --drop 6 70 --max-pause 3 --episodes 9 41
"""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from clean_dataset import keep_frames

W, H = 1280, 720
TW, TH = 300, 225
FONT = cv2.FONT_HERSHEY_SIMPLEX
KEPT, CUT = (90, 200, 90), (60, 60, 200)


def text(img, s, xy, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, s, xy, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, xy, FONT, scale, color, thick, cv2.LINE_AA)


def tile(item, key):
    im = (item[key].permute(1, 2, 0).numpy() * 255).astype(np.uint8)[:, :, ::-1]
    return cv2.resize(im, (TW, TH))


class Video:
    def __init__(self, path: Path):
        self.ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                    "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "23",
                                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                                   stdin=subprocess.PIPE)

    def write(self, img, repeat=1):
        for _ in range(repeat):
            self.ff.stdin.write(img.tobytes())

    def close(self):
        self.ff.stdin.close()
        self.ff.wait()


def card(video, lines, seconds=2.5):
    img = np.full((H, W, 3), 30, np.uint8)
    for i, (s, scale) in enumerate(lines):
        (tw, _), _ = cv2.getTextSize(s, FONT, scale, 2)
        text(img, s, ((W - tw) // 2, 300 + i * 60), scale)
    video.write(img, int(30 * seconds))


def episode(ds, e):
    a, b = int(ds.meta.episodes[e]["dataset_from_index"]), int(ds.meta.episodes[e]["dataset_to_index"])
    rows = ds.hf_dataset.select(range(a, b))
    return a, b, np.stack(rows["action"]), np.stack(rows["observation.state"])


def showcase(video, raw, cln, e, new, args, cams):
    a, b, actions, states = episode(raw, e)
    kept, head, tail, paused = keep_frames(actions, states, args)
    ca = int(cln.meta.episodes[new]["dataset_from_index"])
    n, kept_set = b - a, set(kept.tolist())
    card(video, [(f"episode {e}", 1.3), (f"{n} -> {len(kept)} frames ({n / 30:.1f} s -> {len(kept) / 30:.1f} s)", 0.9),
                 (f"cut: {head} idle at start, {paused} in pauses, {tail} idle at end", 0.8)])
    speed = np.r_[0, np.abs(np.diff(actions, axis=0)).max(1)]
    px0, px1, py0, py1 = 80 + TW, W - 80 - TW, 120, 90 + 2 * TH
    xs = px0 + (np.arange(n) * (px1 - px0) / max(1, n - 1)).astype(int)
    bw = (W - 80) / max(1, n - 1)
    ci = 0
    for f in range(n):
        img = np.full((H, W, 3), 30, np.uint8)
        text(img, f"episode {e}", (20, 40), 1.0)
        cut = f not in kept_set
        left = np.vstack([tile(raw[a + f], k) for k in cams])
        if cut:
            left = cv2.addWeighted(left, 0.55, np.full_like(left, (0, 0, 200)), 0.45, 0)
        img[90:90 + 2 * TH, 40:40 + TW] = left
        text(img, "ORIGINAL", (40, 80), 0.8)
        if cut:
            reason = "idle start" if f < kept[0] else "idle end" if f > kept[-1] else "pause"
            text(img, f"CUT ({reason})", (60, 90 + TH), 1.0, (80, 80, 255), 3)
        text(img, f"{f / 30:5.1f} s", (40, 90 + 2 * TH + 30), 0.7)
        if not cut:  # the cleaned episode only advances on kept frames
            ci = int(np.searchsorted(kept, f))
        img[90:90 + 2 * TH, W - 40 - TW:W - 40] = np.vstack([tile(cln[ca + ci], k) for k in cams])
        text(img, "CLEANED", (W - 40 - TW, 80), 0.8, (120, 255, 120))
        text(img, f"{ci / 30:5.1f} s", (W - 40 - TW, 90 + 2 * TH + 30), 0.7, (120, 255, 120))
        for i in range(n):
            h = int(min(speed[i], 8) / 8 * (py1 - py0 - 40))
            cv2.line(img, (xs[i], py1), (xs[i], py1 - max(1, h)), KEPT if i in kept_set else CUT, 1)
            x = int(40 + i * bw)
            cv2.line(img, (x, H - 70), (x, H - 45), KEPT if i in kept_set else CUT, max(1, int(bw) + 1))
        cv2.line(img, (xs[f], py0), (xs[f], py1), (255, 255, 255), 2)
        text(img, "joint speed (green kept, red cut)", (px0, py0 - 10), 0.55)
        cv2.line(img, (int(40 + f * bw), H - 75), (int(40 + f * bw), H - 40), (255, 255, 255), 3)
        video.write(img)


def dropped(video, raw, e, cams):
    """Last 2.5 s of a dropped episode, and its first 2.5 s."""
    a, b, _, _ = episode(raw, e)
    for label, frames in (("start", range(a, min(b, a + 75))), ("end", range(max(a, b - 75), b))):
        for f in frames:
            img = np.full((H, W, 3), 30, np.uint8)
            item = raw[f]
            img[120:120 + TH, 40:40 + TW * len(cams)] = np.hstack([tile(item, k) for k in cams])
            text(img, f"episode {e} DROPPED - {label}", (40, 70), 0.9, (80, 80, 255))
            text(img, " | ".join(k.split(".")[-1] for k in cams), (40, 110), 0.6)
            video.write(img)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("raw", type=Path)
    p.add_argument("clean", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--drop", type=int, nargs="*", default=[])
    p.add_argument("--episodes", type=int, nargs="*", help="raw episodes to show (default: the 2 with most pause cuts)")
    p.add_argument("--head-keep", type=int, default=5)
    p.add_argument("--tail-keep", type=int, default=10)
    p.add_argument("--still", type=float, default=0.3)
    p.add_argument("--max-pause", type=int)
    args = p.parse_args()

    raw = LeRobotDataset("local/raw", root=args.raw)
    cln = LeRobotDataset("local/clean", root=args.clean)
    cams = [k for k in ("observation.images.overhead", "observation.images.wrist") if k in raw.meta.video_keys]
    keep = [e for e in range(raw.num_episodes) if e not in args.drop]
    shown = args.episodes or sorted(keep, key=lambda e: -keep_frames(*episode(raw, e)[2:], args)[3])[:2]

    video = Video(args.out)
    card(video, [(args.raw.name, 1.2), ("original vs cleaned", 0.9),
                 (f"{raw.num_episodes} -> {cln.num_episodes} episodes, {raw.num_frames} -> {cln.num_frames} frames", 0.8)])
    for e in shown:
        showcase(video, raw, cln, e, keep.index(e), args, cams)
    if args.drop:
        card(video, [("Dropped episodes", 1.3), (" ".join(map(str, args.drop)), 0.9)], 2)
        for e in args.drop:
            dropped(video, raw, e, cams)
    video.close()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
