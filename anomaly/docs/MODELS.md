# Trained models and how to reuse them on another computer

The checkpoints are **not in git** (the repo's root `.gitignore` excludes `*.ckpt`; PaDiM checkpoints are 168 MB, over
GitHub's 100 MB file limit). They are packed in `anomaly_models_2026-12-05.zip` (96 MB, PatchCore only), made on
2026-12-05 and kept next to the repo on the developer's Mac (`Physical_AI/anomaly_models_2026-12-05.zip`); copy it to the other computer
(USB, shared drive, Hugging Face Hub). Unzip it inside `anomaly/` so that `anomaly/runs/<model>/model.ckpt` exists.

A checkpoint holds the *memory bank* of normal patches (PatchCore) or the per-patch statistics (PaDiM). The feature
extractor (resnet18 / ImageNet) is **not** inside; Anomalib downloads it on first use (needs internet once, or a pre-filled
Hugging Face / timm cache). Nothing is "fine-tuned": a model for a new colour or setting is a new memory bank from good
crops of that colour and setting (about 2-7 minutes for PatchCore on a laptop CPU, ~1 minute for PaDiM).

## What is in the zip

| `runs/<name>/model.ckpt` | trained on (good crops only) | settings | note |
| --- | --- | --- | --- |
| `wrist_green_patchcore_ab` | flip-side wrist episodes 0-22, green brick, tight crops (every 5th episode held out) | resnet18, coreset 2 % | best for green; AUROC 0.998 on fake defects; 0.80 on the real black marks (new videos, ep 021-023) |
| `wrist_red_patchcore_ab` | flip-side wrist episodes 23-50, red brick, tight crops (every 5th held out) | resnet18, coreset 2 % | AUROC 0.97 on fake defects; did **not** transfer to the 360-inspecting frames (about 0.5) |
| `real360_red_patchcore_v1` | 360-inspecting wrist, red good episodes 004 + 005, tight crops | resnet18, coreset 5 % | too small a bank: AUROC about 0.5 on the real defects of ep 013-015 |
| `real_hull_patchcore_r18c1` | recording `rec_20261205_073035` (one green Duplo, gloved hand), tight + hull | resnet18, coreset 1 % | AUROC 0.997 on fake defects; early experiment |

**Reference point (reproducible):** `wrist_green_patchcore_ab` scored on green episodes 021-023 of `videos_per_episode_with_good_defect`
gives per-frame AUROC 0.797 (centre zone), 0.886 with a 2 s window mean, 0.932 with 3 s; Anomalib's own threshold flags 94/132 good crops (unusable on new footage). Retrained from scratch with the
commands below: 0.793 / 0.892 / 0.932. Cream needs `--shape quad` crops (see README) and a bank that includes hollow-underside views.

All use the crop recipe of `scripts/cube_crop.py` (colour mask, inferred silhouette, tight crop on grey 127, 224 px,
margin 0.06) and are scored on the centre zone (`score.py --zone-frac 0.3`). Use the same recipe at inference.
The brick colour settings (OpenCV hue, tolerance, min saturation) per colour: green `79 14 110`, red `174 5 150`,
cream `24 8 40`.

## Use a checkpoint

```bash
cd anomaly
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt     # once
unzip ../anomaly_models_2026-12-05.zip                                                      # creates runs/
# crops from a video of the brick (the same recipe as in training), whole video as test
.venv/bin/python scripts/make_dataset.py --video my.mp4 --colour 79 --hue-tol 14 --min-sat 110 --test-every 0 --min-diff 0 --max-images 0 --out data/my
# score; --backbone must match the one used in training (resnet18 for every model above)
.venv/bin/python scripts/score.py --ckpt runs/wrist_green_patchcore_ab/model.ckpt --model patchcore --backbone resnet18 \
    --images data/my/good --out outputs/my
# one decision per window of frames instead of per frame (scores.csv is written by score.py)
.venv/bin/python scripts/aggregate.py --csv outputs/my/scores.csv --good good --bad good --window 2     # see docs/aggregate.md
```

The built-in good/defective label of Anomalib is **not usable on new footage** (it flagged 94 of 132 good crops on the new
green videos): its threshold comes from the training episodes. Rank by score and choose a threshold on data from the
station (see `aggregate.py`).

## Rebuild a model on the other computer (exact commands used)

```bash
# flip-side wrist data, green brick = episodes 0-22 (red = 23-50 with: --colour 174 --hue-tol 5 --min-sat 150)
.venv/bin/python scripts/make_dataset.py --video <episode_000_wrist.mp4 ... episode_022_wrist.mp4> --colour 79 --hue-tol 14 \
    --min-sat 110 --split video --max-images 100 --min-diff 3 --out data/wrist_green
.venv/bin/python scripts/make_fake_defects.py --data data/wrist_green --scale 2.5      # only for a smoke-test defect set
.venv/bin/python scripts/train.py --data data/wrist_green --model patchcore --backbone resnet18 --coreset 0.02 --tag ab --out runs
```

Datasets (`data/`) are not stored either; rebuild them from the videos. The source data on the developer's Mac:
`Physical_AI/RobotX_flip_side_dataset_2026-12-05`, `RobotX_360_inspecting_dataset_2026-12-05`, `videos_per_episode_with_good_defect`.
