# aggregate.py - one decision per window of frames

One blurry or half-hidden frame should not reject a good brick, and a mark that shows in only some frames should still be
caught. `scripts/aggregate.py` reads the `scores.csv` that `score.py` writes and combines the per-frame centre-zone scores
inside a sliding window (default 2 s, step half a window, at least 3 frames), then reports window-level AUROC for several
statistics (`single`, `median`, `mean`, `q75`, `max`) and the max / median window score of every clip.

```bash
.venv/bin/python scripts/aggregate.py --csv outputs/new_green_pc/scores.csv --good green_good --bad green_defect --window 2
```

Frame names must end in `_<seconds>s` (make_dataset.py writes `<video>_<seconds>s.png`); the clip id is the part before it.

Result on the new videos, green brick, earlier flip-side green bank (PatchCore), centre zone (three clips only, so
indicative): per frame 0.80; 2 s window mean 0.89, median 0.83, q75 0.86, max 0.80; 3 s window mean 0.93. The defective clip
(ep 023) has median window score 0.60 against 0.56 and 0.48 for the good clips (ep 021, 022). The max does not help (one odd
frame still wins); mean / median are best. Windows overlap by half, so the real sample size is smaller than the counts.
See `docs/pictures/new_green_window_timeline.jpg`.
