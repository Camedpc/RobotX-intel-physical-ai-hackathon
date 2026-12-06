# Brick inspection with the SO-101 wrist camera — entry points for the orchestrator

State on 2026-12-06. The scan is validated on the real arm; the 3D face mapping and the anomaly models are still being
worked on (see "Not finished" below). Run everything from the repo root with the project's Python (numpy, opencv, scipy, scservo_sdk).

## 1. Scan: rest position -> find the brick -> turn round it -> rest position (one command, 26-30 s)

```
python perception/robot/inspect_brick.py OUT/place --go --no-sweep --hue any --wind minus --then collect OUT
```

- The brick's colour is not given (`--hue any`): the whole brick nearest the drop zone is taken and its hue is read from the pictures.
  Drop zone: `--zone X Y R` in mm in the robot frame, default `200 0 80` (20 cm in front of the base).
- `--then collect OUT` plays the turn `traj/methods/collect.py` (7 s, ~210 frames) and parks the arm (`park.py`).
- Without `--go` nothing moves (plan only).
- Stops by itself if the camera comes too close to the base, if a servo lags, or if the file `outputs/live/STOP` appears.

Written in `OUT/`:

| file | content |
| --- | --- |
| `sweep_wrist.mp4` | 640x480 video of the turn (the one every algorithm below reads) |
| `sweep_1080.mp4` | the same turn at 1920x1080 |
| `sweep_states.npy` | one row per frame: time, joint readings (columns 8:13 are the five joints used by `traj/common.py`) |
| `plan.json` | where the brick was found (`brick_mm`), the path played |
| `place/log.json` | search log, with `hue` (OpenCV 0-180) and `hue_from` |
| `sheet.jpg` | contact sheet of the turn |

Code: `inspect_brick.py` (search and placing), `traj/run_method.py` (plays a path, records), `traj/methods/collect.py` (the path),
`park.py` (return to rest, trunk clearance), `armlib.py` (arm, kinematics, camera, limits), `traj/common.py`, `traj/brick_colour.py`.
`traj/dataset_app.py` (port 8797) is the operator page that was used to record the dataset with this same command.

## 2. Where the brick and its faces are in every frame

```
python perception/robot/traj/poses_any.py OUT            -> OUT/poses.npz, poses.json, poses_sheet.jpg
python perception/robot/traj/unfold6.py OUT [--key KEY]  -> OUT/flat_photo.png, flat.json (+ flat_val_KEY.png, flat_heat_KEY.png with a heat file)
```

- `poses_any.py` decides by itself how the brick lies (`lie`: studs_up / studs_down / side) and gives camera<-brick `R`, `t` per frame.
  `poses.json` has `sure: false` when up/down could not be decided safely. About 30-55 s on a laptop.
- `unfold6.py` paints the photo (and an anomaly heat, if given) on the six faces laid flat.
- Older, standing bricks only: `traj/poses_kin.py`, `traj/unfold.py`.

## 3. Anomaly maps

- Today's exported models are blue only: `anomaly/patchcore_engine/` (training + OpenVINO export, README there) and
  `traj/heat_ov.py OUT MODEL_DIR KEY` -> `OUT/heat_KEY.npz` (needs OpenVINO), which `unfold6.py --key KEY` reads.
- All colours, in progress: `anomaly/multicolour/` (x-batch training/evaluation script `sweep.py`, `analyze.py`) and
  `anomaly/multicolour_A_crop/brick_crop.py`, the current best way to find and cut the brick in a frame for any colour
  (`loc="v2"`: colour model learnt per capture + tracking; no missed frame on the 99 recorded captures).

## Not finished

- No multi-colour model is exported yet, and there is no good/defect decision threshold: the output today is maps, not a verdict.
- Fusing the maps over time on the faces is the next step.
- `poses_any.py` mistakes studs_down for studs_up on 2 of 99 captures (tape over the tube of the hollow face; flagged `sure: false`).
- The safety check of the turn measures the camera distance from the frame origin, not from the trunk.
