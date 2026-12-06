# Orchestrator: scan, detect, flip, scan, decide, sort

One inspection cycle for a cube that is already on the inspection zone, with a live web page.

```text
SCAN top ─► DETECT ─► FLIP ─► SCAN flipped ─► DETECT ─► DECIDE ─► SORT ─► (NEXT CUBE) ─► idle
visual      PatchCore  Pi0.5   visual          PatchCore  either    Pi0.5    not wired yet
servo       OpenVINO   Studio  servo           OpenVINO   side ≥    Studio
                                                          threshold
```

The operator types where things go ("sort anomalies in red plate"). The sentence is only used to choose a plate
for each verdict; the sort policy always receives one of the two instructions it was trained on.

## Run it

From `src/orchestrator` (needs [uv](https://docs.astral.sh/uv/)):

```bash
uv run run.py --mode mock
```

```bash
uv run run.py --mode sim
```

```bash
uv run run.py
```

Then open <http://127.0.0.1:8770>.

| Mode | Scan | Anomaly check | Flip and sort | Needs |
| --- | --- | --- | --- | --- |
| `mock` | drawn frames | made-up scores | timers | nothing: for the UI and the flow |
| `sim` | the real controller in MuJoCo | the real model | timers | `(cd ../sim && uv sync && uv run python make_scene.py)` once |
| `real` (default) | the arm | the real model | Pi0.5 in Studio | Studio running with no session open, arm and cameras free |

`--once` runs a single cycle in the terminal without the web page. `uv run pytest` runs the tests.

## Before the first real run

1. Studio must be running (`setup/studio.sh`) and **no session open in the Studio UI**: the orchestrator opens
   its own session on the `sorting_station_rgb` environment, and only one session can hold the arm.
2. Check the IDs in [`config.toml`](config.toml): project, environment, the two model IDs, the serial port.
3. Set the threshold. The default (0.58) comes from three wrist clips, not from this station. Scan a few good
   cubes, read their scores on the page, and put the threshold just above them. It can be changed on the page.
4. Keep a hand on **Stop**: it interrupts the scan script (the arm then holds with torque on) or stops the policy
   (the follower holds its pose).

## State of each step (2026-12-06)

| Step | Code | Checked how |
| --- | --- | --- |
| Pipeline, prompt, decision, Stop | `pipeline.py`, `routing.py` | 17 unit tests; mock and sim cycles in the browser |
| Scan | `visual_servo/real_servo.py --headless` as a subprocess | In MuJoCo only. **No real-arm run has reached the scan phase yet**: the saved real runs stop in CENTER or DESCEND |
| Anomaly check | `anomaly_check.py` | Real model on sim frames, about 17 ms per frame on the Arc iGPU. **Only a green-brick model exists**; other colours are scored with it and flagged as unreliable |
| Flip, sort | `studio.py`, `blocks_real.py` | **Not run yet.** Written against Studio's WebSocket API from its source; nothing was sent to the arm |
| Next cube | `[next]` in the config | Not wired: waits for the picker (`approach_cube` + a grasp-to-place policy) |

Things that will show up on the first real run:

- **Two model loads per cube.** Studio keeps one policy per session, and flip and sort are two 6 GB models.
  The page shows the load time; it has not been measured here.
- **End of a rollout.** A policy never says "done". The orchestrator stops it when no joint has moved more than
  1.5° for 1.5 s (after a minimum time), or at a time limit. Both are in `config.toml`, per policy.
- **Hand-over of the arm.** Before each scan the orchestrator asks Studio to unload its environment so the
  script can open the serial port and the wrist camera, and loads it again for the next policy.

## Files

| File | What |
| --- | --- |
| `run.py` | entry point: mode, config, web server |
| `pipeline.py` | the cycle, the state the page shows, Start/Stop |
| `routing.py` | operator sentence → plate per verdict → sort instruction |
| `blocks_real.py` | scan subprocess, anomaly check, Studio policies, arm hand-over |
| `blocks_mock.py` | drawn stand-ins |
| `anomaly_check.py` | brick crop + PatchCore on OpenVINO + centre-zone score, as in `anomaly/docs` |
| `studio.py` | Studio runtime-session client (WebSocket) |
| `server.py`, `ui.html` | the page: state by server-sent events, images from `runs/` |
| `models/patchcore_green/` | the green-brick PatchCore export (25 MB), same file as in the benchmark kit |
| `config.toml`, `config.sim.toml` | settings; the sim file is laid over the main one |

Each launch writes `runs/<time>/cycle_NNN/` (scan frames, heat maps, results); the folder is git-ignored.

## Adding a block

A block is a script that does one thing with the arm, exits 0 on success, writes a result JSON, and leaves the
serial port closed (the convention of `align_cube.py` and `approach_cube.py`). To add one, give `Blocks` in
`pipeline.py` a method, call the script from `blocks_real.py` with `_run_script`, and add a stand-in to
`blocks_mock.py`.
