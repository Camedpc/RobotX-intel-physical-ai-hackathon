# Hand guard: stop the arm when a hand enters the workspace

`perception.safety` watches the overhead feed for a human hand and tells the robot loop to stop. (The same package also holds
`bricks.py`, the separate loose-bricks / out-of-reach alarms run by `scripts/safety_check.py`.) The detector is a small
**YOLO hand model run through OpenVINO** (`YoloHandGuard`); an older skin-colour check is kept as an optional, non-default
alternative (`make_guard("colour")`, last section).

## How it works

Per frame: letterbox to 640x640, one OpenVINO inference, decode + NMS, keep boxes with score >= `conf` (0.5) and a minimum
size, optionally only those touching the danger zone polygon. **Stop after 2 positive frames in a row, release after 0.75 s
with none** (stop fast, resume slowly). No calibration is needed and the arm may be anywhere. It looks at shape and texture,
so bowls, bricks, shadows and the white arm are not hands (the plain skin-colour check could not tell them apart).
Device: first of **NPU, GPU, CPU** that compiles and runs the model (`YoloHandConfig.device` forces one; `cache_dir` makes
NPU/GPU starts fast). Runtime needs only `openvino`, `opencv`, `numpy`.

Fail-safe: model missing or compiled on no device -> construction raises; no frames for 0.5 s, a hung thread, an inference
exception, or not started yet -> `GuardRunner` reports NOT safe.

## Using it

```python
from perception.safety import GuardRunner, YoloHandConfig, YoloHandGuard

guard = YoloHandGuard(YoloHandConfig.with_zone_file("roi.json", cache_dir="ov_cache"))   # zone optional; default = whole frame
print(guard.device)                       # "NPU" / "GPU" / "CPU"
runner = GuardRunner(guard, on_stop=lambda why: robot.hold(), max_hz=10)
runner.start()

# camera loop (any thread, never blocks, newest frame wins):
runner.submit(frame.color)

# robot control loop, EVERY step, before sending an action:
safe, why = runner.status()
if not safe:
    hold_position()          # keep sending the current joint positions; do not send the policy's action
```

Check `status()` on every control step instead of relying only on `on_stop`: it is computed when read. Prefer *hold position*
to cutting torque (a torque-off SO-101 drops under gravity). The danger zone should include the arm's whole reach, not just the
brick area. Try it without a robot: `python scripts/hand_guard_demo.py VIDEO.mp4 [--device NPU] [--zone roi.json]`.

## Measured (2026-12-06, Apple-silicon Mac CPU; NO Intel hardware was available)

| | |
| --- | --- |
| Real hands | `rec_20261205_043242_raw.mp4` (1280x720, 173 s, one person, hands resting / moving bricks / reaching to the arm base): first STOP at 2.3 s when the hand appears, then held for 99.6 % of the frames; every frame with a hand visible is detected on the 40 % of the video held out of training (the only misses are the last 1.3 s, when the hands have left) |
| False stops | 0 on all 11 hand-free robot episodes (arm moving), incl. 3 held-out ones; 0/165 held-out robot-only frames show any hand score >= 0.25 |
| Public weights, untouched | reported the robot gripper as a hand (up to 0.72; 12 of ~530 sampled frames >= 0.5) -> unusable as a stop, hence the fine-tune |
| Cost, CPU fallback | ~57-66 ms CPU per inference (1-2 threads) = **80-87 % of one core at 15 Hz**, about 11 ms wall with all cores. ~100x the colour check. Use 8-10 Hz on CPU. |
| Cost, NPU / iGPU | **not measured yet**: run `scripts/hand_guard_demo.py VIDEO --no-show --device NPU` (then `GPU`) on the target and compare |

## Honest limits

* **Training data is thin**: one person, one recording, labels are pseudo-labels (the public model + a colour blob rule, checked
  by eye on a contact sheet, never hand-labelled). Held-out = the later 40 % of the same recording and 3 episodes from the
  same sessions, so numbers are optimistic for a new person, lighting, camera angle, gloves or sleeves.
* The robot negatives come from a different camera view than the hand recording: the model has never seen the arm moving in the
  hand-recording view. Re-record on the real rig (a few minutes, several people, arm moving with nobody in view) and retrain
  with `training/hand_yolo/`.
* A first version missed hands reaching to the arm base because I had excluded that area when labelling; fixed by deciding
  on evidence (a skin-coloured blob), not position. Watch for the same class of mistake with new data.
* Reaction time = 2 frames at the guard rate (~0.2 s at 10 Hz) + inference + frame latency. Keep the arm slow near people.
* A software aid, not a certified safety function: keep a physical stop within reach of the operator.

## Optional: the colour check (`make_guard("colour")`, not the default)

Skin-chroma pixels that changed from an empty-scene reference, size-filtered and debounced; 0.35 ms per frame (0.7 % of a
core at 20 Hz), needs `guard.calibrate()` with the area clear. It stays useful as a cheap extra cue but is **not** trusted as
the stop authority: it needs recalibration whenever a skin-toned object (an orange bowl) is moved, cannot see gloves, and its
only notion of "hand" is colour. On the same recording it found a hand in 98.7 % of frames and none on the 11 episodes, but it
also reported a moved orange bowl as a hand (fixed by narrowing the Cr range to <= 175).
