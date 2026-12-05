# visualize_video.py - run the whole pipeline on a video and draw every step

```bash
.venv/bin/python scripts/visualize_video.py --video rec.mp4 --ckpt runs/real_hull_patchcore_r18c1/model.ckpt \
    --model patchcore --backbone resnet18 --colour green --mark --video-out --out outputs/video_demo
```

Per sampled frame (`--sample-fps`, default 6): find the brick by colour -> colour mask -> dark pixels added -> one clean blob, holes
filled -> inferred silhouette (`--shape hull|quad`) -> tight crop on grey -> centre zone -> model -> anomaly map and score.

| output | content |
| --- | --- |
| `steps_1.png`, `steps_2.png` | ten steps for chosen frames: found brick, search window, colour mask, + dark pixels, clean blob, silhouette, crop, centre zone, anomaly map, anomaly map with a painted mark |
| `timeline.png` | centre-zone score over the whole video; held-out blocks, 2 s window mean, dropped frames per reason |
| `gallery.png` | held-out frames with the highest / lowest scores (original zoom next to the anomaly map), and painted-mark examples |
| `hist.png`, `filters.png` | score distributions; how many frames each filter dropped |
| `annotated.mp4` (`--video-out`) | the video with the brick outline, the crop, the anomaly map and a cursor on the timeline |
| `scores.csv` | per-frame scores |

`--block-s` / `--test-every` must match how the model was trained (default 4 s blocks, every 5th held out): frames in those blocks are
the only ones the model has not seen, and only those are used for the "held-out" statistics. A video without defects tests false
alarms; `--mark` paints synthetic black marks on the held-out crops so a detection can be seen (synthetic, same recording).

Example (recording `rec_20261205_073035`, PatchCore trained on its own blocks): held-out good median 0.275, with painted mark 0.511,
AUROC 0.985 (synthetic marks, same recording: shows the mechanism, not real accuracy). Pictures: `docs/pictures/video_073035_*.jpg`.
