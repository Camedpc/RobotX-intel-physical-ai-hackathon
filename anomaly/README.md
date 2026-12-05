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
| `scripts/cube_crop.py` | **cube-only crops (v2).** Segments the brick by colour, fills glare holes inside it, crops tight and paints everything else (table, gripper, hand, bowls) one grey. Also the centre-zone mask and `zone_score` used for decisions. Import it at inference too |
| `scripts/make_crops_from_images.py` | the same tight-crop recipe for **folders of PNG frames** (datasets that come as still images, e.g. `anomaly_images/<camera>/good|defect`); `--prefix ep004 ep005` selects episodes; reports what each filter dropped |
| `scripts/aggregate.py` | combines per-frame scores into one decision per window of frames / per clip ([docs/aggregate.md](docs/aggregate.md)); reads the `scores.csv` that `score.py` now writes |
| `scripts/make_fake_defects.py` | adds a synthetic dot / glare / missing chunk / wrong-colour stain / scratch to each `test_good/` crop -> `defect/` (smoke test only). On tight crops the flaw lands near the centre of the brick and never on the grey background |
| `scripts/train.py` | `Folder` datamodule + `Padim` or `Patchcore`, `Engine.fit`, evaluates, saves `model.ckpt`; `--export-openvino` also writes `model.xml` |
| `scripts/score.py` | `Engine.predict` over folders; per-folder table, AUROC for the whole image and for the **centre zone**, heatmap overlays |
| `scripts/montage.py` | one picture from the overlays: score histogram, best/worst good crops, caught/missed defects |

`data/`, `runs/`, `outputs/` and `.venv/` are generated (git-ignored). Tests: `.venv/bin/python -m unittest discover -s tests`.

## Documentation

- [docs/MODELS.md](docs/MODELS.md) - the trained models (PatchCore checkpoints are NOT in git, packed in a zip), what each was trained on, how to use / rebuild them on another computer.
- [docs/aggregate.md](docs/aggregate.md) - window / clip decisions.
- [docs/pictures/](docs/pictures/) - result pictures (side by side: original pixels | anomaly map).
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

## v2: cube-only crops and centre-zone score

`make_dataset.py` now defaults to `--crop tight`; `--crop loose` is the old recipe. Why: the old crop was about half
background, and a white gripper next to the brick looks like glare to the model.

Synthetic check (`green brick + white gripper hugging a side`, PaDiM, trained on videos where the gripper was never
on the top side, then scored on a video where it is): **loose crops flagged 80/80 normal crops** (score 0.52-0.70 vs
0.16-0.28 for normal test crops); **tight crops flagged 0/80** (0.25-0.31, same as normal), while 55/56 fake defects were
still caught. This is a synthetic scene, so it shows the mechanism, not the real accuracy.

- The brick's shape is known, so its silhouette is **inferred**: convex hull of the colour mask (`hull_fill`, `--no-hull`
  to turn off). Dark regions (hollow underside, shaded faces) are included; pale unsaturated pixels (table, white arm) in the
  hull corners are not. Dark pixels of the brick's hue are also recovered next to the bright part (`dark_val`, `dark_sat`).
  Frames where the raw colour mask is very ragged (brick mostly lost in shadow) are dropped (`--min-solidity`).
- Glare or a mark inside the brick is kept (holes enclosed by brick colour are filled); the gripper at the brick edge is not.
- `score.py` decides on the anomaly map inside the **centre zone** of the brick (`--zone-frac 0.3`, 0 = whole image), because
  silhouette edges are noisy and marks are made near the centre of a side. Old loose datasets are scored on the whole image.
- Not done yet (needs real footage): rotating crops to a canonical orientation, physical-scale (depth) sizing, per-face models,
  aggregating scores over frames of one track id.

### Real recording `rec_20261205_073035` (one green Duplo 2x2, later a 2x4, black-gloved hand)

PaDiM / resnet18 / fake defects at brick centres / held-out time blocks (about 70-90 crops, so +-0.04 is noise):

| crops | scoring | AUROC | note |
| --- | --- | --- | --- |
| loose (old) | whole image | 0.81 | |
| tight, no hull | whole image / centre zone | 0.76 / 0.91 | hollow underside left as a hole -> false alarms |
| tight + hull | whole image / centre zone | 0.78 / 0.87 | hollow-underside false alarms gone; remaining ones are rare standing 2x4 views |

The centre-zone score is what makes tight crops pay off. Soft glare patches are still the hardest fake defect.
PaDiM with `wide_resnet50_2` did not finish in 15 min on the Mac CPU; PatchCore was not run (use the Intel laptop).

### Wrist-camera episodes (`RobotX_flip_side_dataset_2026-12-05`, 51 episodes, whole episodes held out)

Green brick = episodes 0-22 (`--colour 79 --hue-tol 14 --min-sat 110`), red brick = episodes 23-50
(`--colour 174 --hue-tol 5 --min-sat 150`), `--split video`. Fake defects 2.5x size (`make_fake_defects.py --scale 2.5`).
Centre-zone AUROC, resnet18, PatchCore coreset 2 %:

| model | crops | green | red |
| --- | --- | --- | --- |
| PaDiM | loose | 0.79 | 0.85 |
| PaDiM | tight | 0.89 | 0.92 |
| PatchCore | loose | 0.96 | 0.94 |
| PatchCore | tight | 0.998 | 0.97 |

Tight crops help with both models; PatchCore beats PaDiM. Still fake defects only; about 110-120 held-out crops per colour.

### New videos with real black marks (`videos_per_episode_with_good_defect`, episodes 016-026, wrist camera)

Labels inferred from the frames (no label file): good = 016-017 cream, 018-020 red, 021-022 green; defect = black marker patches on
023 (green) and 024-026 (cream). With the **earlier flip-side green bank** (no retraining) the anomaly map lands exactly on the
black marks; centre-zone AUROC per frame 0.80 (PatchCore) / 0.78 (PaDiM), 0.89 with a 2 s window mean. The built-in Anomalib
threshold is useless on new footage (flags 94/132 good crops). Cream and red were not scored (no cream bank from the flip-side
data). Next planned: build the bank from the new good episodes of the same colour and test on episodes the bank never saw.
Pictures: `docs/pictures/new_green_side_by_side.jpg`, `new_green_window_timeline.jpg`.

### 360-inspecting wrist frames (real defects ep013-015: white marks / broken corner, red brick) - negative result

Models trained on the flip-side red episodes did not transfer (AUROC about 0.5, 374/601 good crops flagged); even a PatchCore trained on this
dataset's own good red episodes 004+005 (393 crops) tested on episode 012 scored about 0.5. Reasons: only three red good episodes
(small pose coverage), glare on glossy studs (the top false alarms), labels per episode (many defect frames do not show the marked face),
white marks near the silhouette edge are cut away by the pale-pixel rule of `hull_fill`, and gripper tips notch the outline.
Picture: `docs/pictures/real360_red_side_by_side.jpg` (model trained on the two episodes).

## Limits

- Fake defects are only a smoke test. Real defects are announced at kickoff; put real defective crops into `data/<name>/defect/`
  (delete `fake_*.png`) and re-run `train.py` / `score.py`.
- Use the same crop recipe (`cube_mask` + `tight_crop`, or `crop_square` for loose) at training and inference.
- A glare spot that touches the brick's silhouette (not enclosed) is cut out of the colour mask, so it is partly hidden.
- One model per colour vs one for all colours is untested (only green so far).
- Anomalib's default threshold comes from a validation split built from the held-out set, so it is slightly optimistic. Choose
  the threshold on data from the real station.
