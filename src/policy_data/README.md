# Policy data cleaning (ACT / SmolVLA)

Check and clean a dataset recorded in Physical AI Studio (LeRobot v3) before training a policy.

```text
inspect_dataset.py ─► report.csv + contact sheets ─► you pick --drop ─► clean_dataset.py ─► compare_video.py
   flags bad episodes                                                     drop, trim, cut pauses   before/after MP4
```

## Setup

```bash
cd src/policy_data && uv sync
```

Uses lerobot 0.7.0 (same as Studio's backend) and the CPU build of PyTorch; nothing here trains.

## 1. Get the dataset

Studio → **Datasets** → your dataset → **Export dataset**, unzip it, or copy
`~/.local/share/physicalai/datasets/<id>/` from the station laptop. Never edit that folder in place:
every script writes a new one.

## 2. Inspect

```bash
uv run inspect_dataset.py ~/data/flip_side_raw ~/data/flip_side_report
```

Prints one line per episode and a suggested `--drop` list. Writes `report.csv` and `sheet_NNN.jpg`
(overhead + wrist at start, 25 %, 50 %, 75 % and end of each episode). **Look at the sheets before
dropping anything.**

| Flag | Meaning | Usual action |
| --- | --- | --- |
| `starts_mid_motion` | first pose far from the rest pose: recording started late | drop |
| `ends_away_from_rest` | last pose far from the rest pose: recording stopped early | drop |
| `cut_off` | arm still moving fast on the last frames | drop |
| `long_pause` | operator hesitated for over a second | keep, `--max-pause` fixes it |
| `wrap_<joint>` | a command jumps by ~200 (leader joint turned past its end) | keep if the follower's motion is wanted |

## 3. Clean

```bash
uv run clean_dataset.py ~/data/flip_side_raw ~/data/flip_side_clean --drop 1 15 17 18 30 35 36 --max-pause 3
```

- drops the listed episodes and renumbers the rest
- trims still frames at the start and end of every episode (keeps 5 before the first move, 10 after the last)
- `--max-pause 3` shortens every pause inside an episode to 3 frames ("still" = commanded and
  measured joints, gripper included, change less than 0.3°/frame)
- recomputes the stats; `CLEANING.txt` in the output lists what was cut per episode

Without `--max-pause` only metadata changes and the videos are copied as they are. With it, the
videos are re-encoded (AV1, `--crf 26`), a few minutes per dataset.

Zip the output folder's contents and import it in Studio (**Datasets → Import dataset**):

```bash
cd ~/data/flip_side_clean && zip -qr0 ../flip_side_clean.zip .
```

## 4. Compare

```bash
uv run compare_video.py ~/data/flip_side_raw ~/data/flip_side_clean flip_compare.mp4 --drop 1 15 17 18 30 35 36 --max-pause 3
```

Plays the two episodes with the most pause cuts (or `--episodes 4 12`) side by side, original with
cut frames tinted red next to the cleaned one, then the start and end of every dropped episode.
Pass the same options as to `clean_dataset.py`.

## What we ran (2026-12-05)

| Dataset | Policy | `--drop` | Episodes | Minutes |
| --- | --- | --- | --- | --- |
| sort to plate (red / blue) | SmolVLA | `6 70` | 75 → 73 | 13.5 → 11.5 |
| 360 inspecting | ACT | `4` | 27 → 26 | 8.8 → 6.9 |
| flip on its side | ACT | `1 15 17 18 30 35 36` | 51 → 44 | 14.5 → 10.6 |

All with `--max-pause 3`. The datasets themselves are not in git (`datasets/` is ignored).

## Notes

- Repeated camera frames (the same image twice in a row) are normal: the cameras deliver a bit under
  30 fps. They are reported, not removed.
- The cleaned videos are one file per camera, so some exceed Studio's usual 200 MB per file. LeRobot
  and Studio read them fine.
- macOS `._*` files on USB sticks are ignored.
