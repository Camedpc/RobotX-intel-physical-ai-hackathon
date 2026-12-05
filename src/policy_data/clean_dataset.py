"""Clean a LeRobot v3 dataset recorded in Physical AI Studio before training a policy.

Drops whole episodes, trims the idle frames at the start and end of every episode (arm still,
often a hand placing the brick) and, with --max-pause, shortens pauses inside an episode (operator
hesitating, typically while lining up the grasp) to a few frames. Still means both the commanded
action and the measured joints change less than --still degrees per frame, gripper included.

Without --max-pause only parquet metadata is rewritten: the videos are copied unchanged and each
episode's video window is moved, so there is no quality loss. Cutting frames inside an episode
re-encodes the videos (AV1, --crf).

Run with a Python that has lerobot (Studio's backend venv, or `uv tool install lelab`):
    python clean_dataset.py SRC DST --drop 6 70 --max-pause 3
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
from lerobot.datasets.io_utils import write_stats

NUMERIC = ["action", "observation.state", "timestamp", "frame_index", "episode_index", "index", "task_index"]


def files(folder: Path, pattern: str) -> list[Path]:
    """Sorted matches, skipping macOS "._*" resource-fork files left on USB sticks."""
    return sorted(f for f in folder.glob(pattern) if not f.name.startswith("._"))


def keep_frames(actions: np.ndarray, states: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, int, int, int]:
    """Frame indices to keep in one episode, plus how many were cut at the head, tail and in pauses."""
    n = len(actions)
    # moving while either the command or the arm changes (the arm can lag a held command by a second)
    moving = np.where((np.abs(np.diff(actions, axis=0)).max(1) > args.still)
                      | (np.abs(np.diff(states, axis=0)).max(1) > args.still))[0]
    if not len(moving):
        return np.arange(n), 0, 0, 0
    start, end = max(0, moving[0] - args.head_keep), min(n, moving[-1] + 2 + args.tail_keep)
    keep = np.ones(n, bool)
    keep[:start] = keep[end:] = False
    if args.max_pause is not None:
        # frame i is still when nothing moved since frame i-1
        still = np.r_[False, (np.abs(np.diff(actions, axis=0)).max(1) < args.still)
                      & (np.abs(np.diff(states, axis=0)).max(1) < args.still)]
        i = start
        while i < end:
            j = i
            while j < end and still[j]:
                j += 1
            if j - i > args.max_pause:
                keep[i + args.max_pause:j] = False
            i = max(j, i + 1)
    return np.where(keep)[0], start, n - end, int(keep[start:end].size - keep[start:end].sum())


def reencode(src_files: list[Path], wanted: list[tuple[int, int]], out: Path, fps: int, crf: int) -> None:
    """Write the (file_index, frame_number) frames of *src_files*, in order, to one AV1 file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    targets = iter(wanted)
    nxt = next(targets, None)
    with av.open(str(out), "w") as dst:
        stream = dst.add_stream("libsvtav1", rate=fps, options={"crf": str(crf), "preset": "10"})
        stream.pix_fmt, stream.codec_context.gop_size = "yuv420p", 2
        count = 0
        for fi, path in enumerate(src_files):
            with av.open(str(path)) as src:
                for fn, frame in enumerate(src.decode(video=0)):
                    if nxt != (fi, fn):
                        continue
                    if count == 0:
                        stream.width, stream.height = frame.width, frame.height
                    frame = frame.reformat(format="yuv420p")
                    frame.pts, frame.time_base = count, Fraction(1, fps)
                    dst.mux(stream.encode(frame))
                    count += 1
                    nxt = next(targets, None)
        dst.mux(stream.encode())
    if nxt is not None or count != len(wanted):
        raise RuntimeError(f"{out}: wrote {count} of {len(wanted)} frames")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--drop", type=int, nargs="*", default=[], help="episode indices to remove")
    p.add_argument("--head-keep", type=int, default=5, help="still frames kept before the first motion")
    p.add_argument("--tail-keep", type=int, default=10, help="still frames kept after the last motion")
    p.add_argument("--still", type=float, default=0.3, help="max per-frame joint change (deg) that counts as still")
    p.add_argument("--max-pause", type=int, help="shorten still runs inside an episode to this many frames")
    p.add_argument("--crf", type=int, default=26, help="AV1 quality when re-encoding (lower = better)")
    args = p.parse_args()

    if args.dst.exists():
        raise SystemExit(f"{args.dst} exists; remove it first")
    (args.dst / "meta").mkdir(parents=True)
    shutil.copy(args.src / "meta" / "tasks.parquet", args.dst / "meta")

    info = json.loads((args.src / "meta" / "info.json").read_text())
    fps = info["fps"]
    data_files = files(args.src / "data", "*/*.parquet")
    data = pa.concat_tables(pq.read_table(f) for f in data_files)
    ep_table = pa.concat_tables(pq.read_table(f) for f in files(args.src / "meta" / "episodes", "*/*.parquet"))
    episodes = ep_table.to_pandas().sort_values("episode_index")
    video_keys = [k for k, v in info["features"].items() if v["dtype"] == "video"]

    ep_col = data.column("episode_index").to_numpy()
    actions = np.stack(data.column("action").to_numpy(zero_copy_only=False))
    states = np.stack(data.column("observation.state").to_numpy(zero_copy_only=False))
    rows, sources, new_eps, ep_stats, log = [], [], [], [], []
    for _, ep in episodes.iterrows():
        old = int(ep["episode_index"])
        if old in args.drop:
            log.append(f"episode {old}: dropped")
            continue
        idx = np.where(ep_col == old)[0]
        kept, head, tail, paused = keep_frames(actions[idx], states[idx], args)
        n, new, first = len(kept), len(new_eps), sum(len(r) for r in rows)
        rows.append(idx[kept])
        sources.append({k: (int(ep[f"videos/{k}/file_index"]),
                            round(ep[f"videos/{k}/from_timestamp"] * fps) + kept) for k in video_keys})
        log.append(f"episode {old} -> {new}: {n} of {len(idx)} frames kept "
                   f"(-{head} head, -{tail} tail, -{paused} in pauses)")

        ep = ep.to_dict()
        ep["episode_index"], ep["length"] = new, n
        ep["dataset_from_index"], ep["dataset_to_index"] = first, first + n
        ep["data/chunk_index"], ep["data/file_index"] = 0, 0
        for k in video_keys:
            if args.max_pause is None:  # contiguous: same video, shifted window
                ep[f"videos/{k}/from_timestamp"] += kept[0] / fps
            else:  # re-encoded: episodes follow each other in one file per camera
                ep[f"videos/{k}/chunk_index"], ep[f"videos/{k}/file_index"] = 0, 0
                ep[f"videos/{k}/from_timestamp"] = first / fps
            ep[f"videos/{k}/to_timestamp"] = ep[f"videos/{k}/from_timestamp"] + n / fps
        new_eps.append(ep)

    if args.max_pause is None:
        shutil.copytree(args.src / "videos", args.dst / "videos")
    else:
        jobs = {}
        with ProcessPoolExecutor(len(video_keys)) as pool:
            for k in video_keys:
                src_files = files(args.src / "videos" / k, "*/*.mp4")
                wanted = [(src[k][0], int(f)) for src in sources for f in src[k][1]]
                if wanted != sorted(wanted):
                    raise SystemExit(f"{k}: episodes are not stored in order; can't stream-encode")
                out = args.dst / "videos" / k / "chunk-000" / "file-000.mp4"
                jobs[k] = pool.submit(reencode, src_files, wanted, out, fps, args.crf)
                info["features"][k]["info"]["video.crf"] = args.crf
            for k, job in jobs.items():
                job.result()
                print(f"encoded {k}")

    keep = np.concatenate(rows)
    out = data.take(pa.array(keep))
    lengths = [len(r) for r in rows]
    frame_index = np.concatenate([np.arange(n) for n in lengths])
    replace = {
        "frame_index": frame_index.astype(np.int64),
        "timestamp": (frame_index / fps).astype(np.float32),
        "episode_index": np.repeat(np.arange(len(lengths)), lengths).astype(np.int64),
        "index": np.arange(len(keep), dtype=np.int64),
    }
    for name, values in replace.items():
        i = out.schema.get_field_index(name)
        out = out.set_column(i, out.schema.field(i), pa.array(values, type=out.schema.field(i).type))
    (args.dst / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(out, args.dst / "data" / "chunk-000" / "file-000.parquet")

    # Per-episode and global stats for the numeric features; image stats are kept as recorded.
    df = out.to_pandas()
    feats = {k: info["features"][k] for k in NUMERIC}
    for e, ep in enumerate(new_eps):
        g = df[df["episode_index"] == e]
        stats = compute_episode_stats({k: np.stack(g[k].values) if k in ("action", "observation.state")
                                       else g[k].to_numpy() for k in NUMERIC}, feats)
        ep_stats.append(stats)
        for k, s in stats.items():
            for stat, value in s.items():
                col = f"stats/{k}/{stat}"
                if col in ep:
                    ep[col] = np.asarray(value).reshape(np.shape(ep[col]))
    (args.dst / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(new_eps, schema=ep_table.schema),
                   args.dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    stats = json.loads((args.src / "meta" / "stats.json").read_text())
    stats.update({k: {s: np.asarray(v).tolist() for s, v in d.items()} for k, d in aggregate_stats(ep_stats).items()})
    write_stats(stats, args.dst)

    info.update(total_episodes=len(new_eps), total_frames=len(keep), splits={"train": f"0:{len(new_eps)}"})
    (args.dst / "meta" / "info.json").write_text(json.dumps(info, indent=4))

    tasks = pq.read_table(args.dst / "meta" / "tasks.parquet").to_pandas()
    names = dict(zip(tasks["task_index"], tasks.index))
    per_task = df.groupby("task_index")["episode_index"].nunique()
    summary = [f"{len(new_eps)} episodes, {len(keep)} frames ({len(keep) / fps / 60:.1f} min), "
               f"was {len(episodes)} episodes, {len(data)} frames"]
    summary += [f"  {names[t]!r}: {c} episodes" for t, c in per_task.items()]
    (args.dst / "CLEANING.txt").write_text("\n".join(summary + [""] + log) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
