# anomaly

Anomalib tooling for the sorting pipeline (DETECT stage): build a dataset of **good** cube crops from a video, train a model
on it, score new crops. Separate from `../perception`: it only *reads* the files the perception app records and imports
nothing from it.

```
video of a cube ──► make_dataset.py ──► data/<name>/good, test_good, preview.jpg
 (or perception          │
  recording + tracks)    │      make_fake_defects.py ──► defect/   (fake flaws, smoke test only)
                         ▼                                   │
                      train.py ◄─────────────────────────────┘
                         │  runs/<name>_<model>/model.ckpt
                      score.py ──► score + label + heatmap per crop ──► montage.py ──► summary.png
```

## Quick start

```bash
cd anomaly
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt   # once

# 1. dataset from a video of ONE good cube (details: docs/make_dataset.md)
.venv/bin/python scripts/make_dataset.py --video my_cube.mp4 --colour green --out data/green_cube
#    -> open data/green_cube/preview.jpg and check the crops
# 2. train (PaDiM: ~40 s on a laptop CPU); makes FAKE defects first if defect/ is empty
.venv/bin/python scripts/train.py --data data/green_cube --model padim
# 3. score held-out good crops vs defects, write heatmaps, build one summary picture
.venv/bin/python scripts/score.py --ckpt runs/green_cube_padim/model.ckpt --model padim \
    --images data/green_cube/test_good data/green_cube/defect --out outputs/padim
.venv/bin/python scripts/montage.py --overlays outputs/padim
```

For a team member who only needs to **make datasets**, `pip install numpy opencv-python-headless` is enough.
On the hackathon laptop install `"anomalib[openvino,xpu]"` instead of plain `anomalib` and train with `--accelerator xpu`.
Developed with anomalib 2.8.0 / torch 2.15 on macOS (CPU); the hackathon laptop has 2.7.0 - the scripts use only the
`Folder`, `Engine`, `Padim`, `Patchcore` API, but have not been run on 2.7.0.

## Scripts

| script | what it does |
| --- | --- |
| [`scripts/make_dataset.py`](docs/make_dataset.md) | **video -> dataset.** Finds the cube by colour (or from a perception tracker id), cuts consistent square crops, drops missing / half-hidden / blurred / duplicate frames, splits whole time blocks into `good/` and `test_good/`, writes `manifest.json` and `preview.jpg`. Also holds `crop_square`, the crop recipe to reuse at inference |
| `scripts/make_fake_defects.py` | adds a synthetic dot / glare / missing chunk / wrong-colour stain / scratch to each `test_good/` crop -> `defect/` (smoke test only) |
| `scripts/train.py` | `Folder` datamodule + `Padim` or `Patchcore`, `Engine.fit`, evaluates, saves `model.ckpt`; `--export-openvino` also writes `model.xml` |
| `scripts/score.py` | `Engine.predict` over folders; per-folder score table, AUROC, heatmap overlays |
| `scripts/montage.py` | one picture from the overlays: score histogram, best/worst good crops, caught/missed defects |

`data/`, `runs/`, `outputs/` and `.venv/` are generated (git-ignored). Tests: `.venv/bin/python -m unittest discover -s tests`.

## Documentation

- [docs/make_dataset.md](docs/make_dataset.md) - how to film the video, what the tool does, colour options, several objects,
  using the perception tracker, all options, using the same crop recipe at inference, troubleshooting.

## What the green-brick run showed (`rec_20261205_073035`)

- 422 train / 77 held-out crops; PaDiM trains in ~40 s on the CPU; image AUROC **~0.86** for held-out good vs fake defects.
- Holding out the **last 20 % of the video** gave AUROC ~0.59: a 2x4 brick standing upright appears only at the end, so the
  model rightly called it unseen. Hence interleaved block splits. Lesson: "good" must cover every normal pose, brick type and lighting.
- By defect type (mean PaDiM score, 0-1): stain 0.86, bite 0.76, scratch 0.73, dot 0.65, glare 0.56. Subtle glare is hardest to
  catch - one more reason the antiglare fusion matters. False alarms on good crops come from a hand covering the cube or odd angles.
- PatchCore did **not** finish on the Mac CPU (>45 CPU-minutes, stopped); run it on the Intel laptop (`--accelerator xpu`).
- `--colour auto` on the other recordings picked a **bowl** (largest coloured object) and the tool warned about it. Scenes with
  bowls or several cubes need `--colour` + `--roi`, or the perception tracker (`--key`).

## Limits

- Fake defects are only a smoke test. Real defects are announced at kickoff; put real defective crops into `data/<name>/defect/`
  (delete `fake_*.png`) and re-run `train.py` / `score.py`.
- Crops are sized from the blob area (`--pad`), not a tight bounding box. Use the same recipe (`crop_square`) at training and inference.
- One model per colour vs one for all colours is untested (only green so far).
- Anomalib's default threshold comes from a validation split built from the held-out set, so it is slightly optimistic. Choose
  the threshold on data from the real station.
