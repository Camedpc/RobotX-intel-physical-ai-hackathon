# Presentation webapp

Live visuals for the 4-minute demo: a cube is scanned, flipped, its hidden face is
scanned, the anomaly map decides, and π0.5 places the cube in a bin chosen by an
instruction sentence.

Static page, no build step, no network needed (fonts are vendored).

```text
python -m http.server 8931 --bind 127.0.0.1 --directory presentation
# then open http://127.0.0.1:8931/   (it must be served: the page reads the replay files)
```

Press `F` for fullscreen. The layout keeps a fixed height and stretches to the
screen's aspect ratio, so it fills an ultrawide display.

## What is on screen

- **Instructions** — the two sentences (`ℓ_defect`, `ℓ_clean`) in a band at the top, editable, saved in the
  browser. The one picked by the decision is highlighted and sent to the policy.
- **Figure 1** — three views of the brick: (a) the wrist camera's frame with the visible faces of the tracked brick
  drawn over it; (b) the camera's colours mapped on the faces; (c) the anomaly heat over the photo in dim grey, orange
  to pale yellow as it rises (the rendering of the brick test bench, `inspect_app.html`). Hatched = not seen yet,
  darker = seen but no value yet. (b) and (c) follow the tracked pose; dragging adds a rotation, and clicking the
  three axes shows the default view (brick on its base, studs up). `V` or the next scan goes back to the tracked pose.
  The line under it gives the current step, coverage and the decision.
- **Figure 2** — the same two maps unfolded, so all six faces are visible at once.

## Keys

| Key | Action |
| --- | --- |
| `Space` / `→` | start the next step (or finish the running one) |
| `←` | back one step (from the first step: back to the opening slide) |
| `R` | reset (also resets the 4:00 timer) |
| `A` | auto-run all steps |
| `V` | back to the tracked pose (drops the dragged rotation and the default view) |
| `F` | fullscreen |

## Data: replay of real scans

The page plays back `presentation/data/replay/` (committed, about 19 MB, so the page runs from a fresh clone). It holds, for two recorded scans
(before and after the flip), the brick pose in every frame and the six-face maps as known "so far" every 3 frames.

- The bricks are drawn from the tracked pose (`poses.npz`: rotation and distance, the brick kept at the centre of the
  view), with the wrist camera's focal length. Frames without a trusted pose keep the last one. Dragging adds a rotation
  on top; each scan starts again on the tracked pose.
- The maps are painted by `unfold6.py`'s method (same texels, visibility tests and fusion), redone on the frames seen
  so far. The second scan only fills the faces the first one left unpainted. The flip between the two scans is an
  interpolation between the last pose of scan 1 and the first of scan 2, not a recording.
- The anomaly threshold `τ` on the page is a display placeholder (60 % of the way from the median to the highest heat):
  the pipeline has no calibrated threshold yet.

Rebuild it (needs a checkout with `perception/robot/traj`, and scan folders that hold `sweep_wrist.mp4`, `poses.npz`
from `poses_any.py` and `heat_KEY.npz` from `heat_ov.py`):

```text
python presentation/tools/build_replay.py --perception REPO --scan1 SCAN_BEFORE_FLIP --scan2 SCAN_AFTER_FLIP --key r18 --check
```

About 70 s for two 200-frame scans on a laptop. `--check` compares the final maps of scan 1 with `unfold6.unfold()`.

Fonts: Latin Modern (GUST Font License), from the latex-css project.
