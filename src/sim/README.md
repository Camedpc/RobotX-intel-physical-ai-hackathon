# Lego table simulation (MuJoCo, for Physical AI Studio)

A digital copy of our table for Studio's MuJoCo simulation: SO-101 (white, like ours), the
orange source plate (bricks waiting for inspection), the blue (good) and purple (defective) plates,
Duplo 2×2 bricks (some defective), and the cameras `overhead` + `overhead_depth` (D415 on the tall
tripod, in front of the robot), `side` + `side_depth` (D415 on the mini tripod, at the robot's left) and `wrist`.

Two scenes, one per learned skill; every reset re-randomizes them (random spot, **random face up**, random yaw):

| Scene | Start state | Skill to record |
| --- | --- | --- |
| **Lego table** (`lego_table`) | 1–5 bricks on the orange plate | PICK: take one, drop it on the inspection spot |
| **Lego table (rotate)** (`lego_table_rotate`) | one brick on the inspection spot, the rest on the plate | ROTATE: tip it over |

```
layout.yaml ──make_scene.py──► scenes/lego_table.xml ──► physicalai-mujoco (SO-101 attached) ──► Studio
                              lego_scene.py registers the scene + reset + extra cameras
```

![cameras](docs/cameras.jpg)

## Setup

```bash
uv sync
```

## Run it

Option A: Studio starts it (recommended). Run Studio's backend with the MuJoCo extra
(`uv run --extra xpu --extra mujoco physicalai-studio serve`), then once:

```bash
uv run run_sim.py --install-studio ~/physical-ai-studio/application/backend/.venv
```

Restart Studio, add the **MuJoCo SO-101** robot, and pick **Lego table** or **Lego table (rotate)**
in its simulation scene list.

Option B: run it yourself; Studio attaches to the robot named `mujoco-so101-follow`:

```bash
uv run run_sim.py
```

```bash
uv run run_sim.py --task rotate
```

The 3D viewer is at http://127.0.0.1:9090 and the camera streams at http://127.0.0.1:8080/cameras.
`curl -X POST http://127.0.0.1:8080/reset` re-randomizes the bricks.

## Match it to the real table

Edit `layout.yaml` (metres, robot base = origin, +x straight out, +y to the robot's left):

- Plate positions and colours, which plate is the source / good / defective one, the inspection
  spot, how many bricks start on the source plate, the bricks and their defects
  (`none`, `missing_stud`, `chipped_corner`, `scratch`, `crack`, `stain`).
- Camera `pos`, `look_at` and `fovy`. Put a sim snapshot next to a real frame and nudge
  until they overlap. If you calibrate the real cameras with the ChArUco board, use the
  measured poses directly.
- Keep the camera names identical to the real cameras in Studio (`overhead`, `overhead_depth`, `side`, `side_depth`, `wrist`)
  so sim and real episodes have the same keys and can be mixed in one training run.

## Depth (RealSense)

`overhead_depth` and `side_depth` are the depth streams, each aligned to its colour camera like the real camera's
aligned depth. It is streamed as a colour image so Studio records it like any camera:

- `depth_color.py` maps metres to Turbo colours over a **fixed** range (`near`/`far` in
  `layout.yaml`), black where depth is missing. The real-camera bridge must use the same
  function and the same range, or the policy sees different images in sim and on the real arm.
- Simulated depth is made D415-like: noise growing with distance, and holes at depth edges where
  stereo matching fails (`noise_std`, `edge_jump`).
- Any camera in `layout.yaml` gets a `<name>_depth` stream by adding a `depth:` block.

On a tilted camera the table itself spans most of the range, so 2 cm bricks are only a small
colour change. Narrow `near`/`far` to the working area for more contrast.

## Synthetic Anomalib data

```bash
uv run anomaly_data.py
```

Renders one brick per image straight from MuJoCo (no robot, about a minute) into
`../anomaly/data/sim_bricks/`: `good/` (350, for training), `good_test/` (150) and `defect/` (60 each of
`missing_stud`, `chipped_corner`, `scratch`, `crack`, `stain`). It varies brick size (1x2, 2x2, 2x3, 2x4,
2x2 tall), colour, orientation (studs up or on a side, any yaw), camera angle and distance, lighting
and table shade. Defects sit on the stud face and the camera always sees that face, so no defect image
hides its defect. Then train with `../anomaly/train.py --data data/sim_bricks`.

![samples](docs/anomaly_samples.jpg)

## How to use it well

- **Rehearse everything except the final real-world numbers.** Test the orchestrator loop, camera
  framing, Studio recording, Modal training and OpenVINO export without wearing out the arm.
- **Mix sim and real data, don't replace real data.** Train on many sim episodes plus your real
  ones. A policy trained on sim only usually fails on the real arm, because the
  renders and the brick physics are only approximately real.
- **PICK: demo one consistent rule** (e.g. always the brick closest to the robot). If the demos
  pick different bricks in similar layouts, ACT averages them and grasps between two bricks.
- **The rotate task is the hardest to transfer.** Tipping a 7 g brick depends on friction and
  servo behaviour that MuJoCo only approximates. Treat sim results for it as optimistic.
- **Anomalib:** sim renders of defective bricks are useful for checking the pipeline, but train the
  real detector on real photos.

## Notes

- Pinned to `physicalai-mujoco-plugin~=0.6.1` (the version Studio's `erh2026` branch uses):
  `lego_scene.py` extends the plugin's private scene tables, which may change in later versions.
- `--seed N` makes every reset give the same layout; without it each reset is random.
