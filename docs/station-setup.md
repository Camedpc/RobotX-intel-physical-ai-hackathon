# Station setup: laptop, drivers and SO-101 arms

How we set up the RobotX station (ERH2026 guide, Step 1) on the Intel Core Ultra X9 388H laptop with
Ubuntu 26.04, and the problems we hit. Scripts live in [`setup/`](../setup).

| Step | Command | Time |
| --- | --- | --- |
| 1. Drivers, Node, groups | `setup/setup_host.sh`, then reboot | ~10 min |
| 2. Studio backend venv (provides lerobot) | `cd ~/physical-ai-studio/application/backend && uv sync --extra xpu` | ~5 min |
| 3. Find arm ports | `ls -l /dev/serial/by-id/` → `setup/arms.env` | 1 min |
| 4. Motor IDs (fresh kits only) | `setup/arm.sh scan <role>` → `setup/arm.sh setup <role>` | 10 min/arm |
| 5. Calibrate | `setup/arm.sh calibrate follower` and `... leader` | 5 min/arm |
| 6. Test | `setup/arm.sh teleop` | 2 min |

## 1. Host: Intel drivers, Node.js, groups

```bash
bash setup/setup_host.sh
sudo reboot
```

The script follows the APT route of the
[Intel Edge Pack guide](https://docs.openedgeplatform.intel.com/dev/platform-software/edge-pack/get-started.html)
for Ubuntu 26.04 (Kobuk + Edge Pack repos, `intel-edge-base-standard`). It also installs Node.js (for the
Studio UI) and `clinfo`, and adds you to `render`/`video` (iGPU + NPU) and `dialout` (arm serial ports).

- The laptops do **not** ship with the GPU/NPU user-space drivers. Without them torch prints
  `XPU device count is zero!`, so you can still calibrate arms without them, but nothing runs on the iGPU.
- apt reports Edge Pack as **downgrading Mesa**. It replaces Ubuntu's build of Mesa 26.0.8 with Intel's
  build of the same release; the script passes `--allow-downgrades` for that.
- Enter the sudo password and wait for `SETUP COMPLETE` **before** rebooting. Rebooting at the
  password prompt silently installs nothing.
- Check after the reboot: `clinfo -l` lists the Arc GPU, `ls -l /dev/accel/accel0` exists, `id` shows `render`.

## 2. Arm ports

Plug both control boards in by USB, then:

```bash
ls -l /dev/serial/by-id/
cp setup/arms.env.example setup/arms.env   # set FOLLOWER_PORT / LEADER_PORT
```

Unplug one board to see which `ttyACM` disappears. `ttyACM0`/`ttyACM1` can swap after replugging, so
the `/dev/serial/by-id/...` paths are safer in `arms.env`.

Power: match the supply to the **motor version**, not the arm role. `setup/arm.sh scan <role>` prints each
motor's max-voltage limit: **8 V limit = 7.4 V motors → 5 V supply**. Our station: both arms on **5 V**
(follower 8 V limits; leader gear motors report 12 V but are run on 5 V as standard). Only use 12 V if the
motor stickers say 12 V; 12 V on 7.4 V motors can damage them. USB powers only the board; a board with
no motor power answers `scan` with "No motors responded".

Studio's robot setup shows **"Supply Voltage 5.4V MISMATCH (expected >= 7V)"** for a follower on 5 V. With
7.4 V motors that warning is a false alarm: continue with *Skip to Verification*.

## 3. Motor IDs

```bash
setup/arm.sh scan follower
```

- All 6 IDs at 1 000 000 baud: already configured, go to calibration. (Our follower came like this.)
- Nothing answers: fresh motors (all factory ID 1) or no power. Run `setup/arm.sh setup <role>`:
  it asks for **gripper → wrist_roll → wrist_flex → elbow_flex → shoulder_lift → shoulder_pan**, one
  motor alone on the board each time. Label each motor as you go, then mount and daisy-chain them
  board → 1 → 2 → … → 6.
- Leader gear ratios: shoulder_lift 1/191, elbow_flex 1/345, the other four 1/147.

## 4. Calibration

```bash
setup/arm.sh calibrate follower
setup/arm.sh calibrate leader
```

1. Middle pose (same on both arms): base forward, upper arm up, forearm horizontal, wrist level and
   untwisted, gripper half open → Enter.
2. Move **every joint to both ends**, then Enter. Each MIN/MAX span should be > ~1500 (we got 2200–2600;
   gripper ~1200–1500). wrist_roll isn't listed, which is normal.

Files land in `~/.cache/huggingface/lerobot/calibration/{robots/so_follower,teleoperators/so_leader}/`.
Use the same names (`erh_follower`, `erh_leader`) when adding the arms in Physical AI Studio so it
reuses them.

## 5. Teleoperation test

```bash
setup/arm.sh teleop
```

The follower **jumps to the leader's pose** when torque comes on: start with both arms in the same
pose and nothing in reach. Ctrl+C stops it and drops torque, so hold the follower. Expect a steady 30 Hz
(~33 ms loop, ~3 ms of work).

## 6. Cameras and depth

Studio can't record RealSense depth, so [`src/depth_bridge`](../src/depth_bridge/README.md) publishes both
D415s as virtual USB cameras (`overhead`, `side`, `overhead_depth`, `side_depth`). Run
`bash src/depth_bridge/setup_loopback.sh` once, then `uv run bridge.py` in `src/depth_bridge` before
every Studio session, then start the backend with `setup/studio.sh`.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `Permission denied` on `/dev/ttyACM*` | Not in `dialout`. `setup_host.sh` adds it; `arm.sh` borrows the group via `sudo -g dialout` until you log in again. Ubuntu 26.04 has no `sg`/`newgrp`. |
| Two joints move each other's motor (e.g. wrist_roll ↔ gripper) | Motors mounted in swapped joints. Confirm with `setup/arm.sh monitor` (move one joint, see which row changes), then `setup/arm.sh swap follower 5 6`, then **recalibrate** that arm. |
| A joint barely moves in teleop | Calibration recorded too little range for it (span much smaller than the other arm's). Recalibrate and sweep it fully. Also check motor power: for us a loose supply made elbow/wrist_flex stop. |
| `scan` finds nothing | No motor power (plug in the arm's supply) or the board→first-motor cable is loose. |
| Studio: "Supply Voltage MISMATCH" on the follower | Expected with 7.4 V motors on 5 V (check `arm.sh scan`). Only a problem if the motor stickers say 12 V. |
| A joint is a fixed angle off in Studio's 3D view (we had wrist_roll a quarter turn off) | The middle pose had that joint rotated. `setup/arm.sh shift <role> wrist_roll 1024` (1024 steps = 90°, try `-1024` if it gets worse), then re-check. Do it on **both** arms or teleop will be off by the same angle. Studio's *Recalibrate* button may jump to verification when motors are already calibrated. |
| Studio shows `overhead`/`side`/`*_depth` *Offline* | The depth bridge isn't running (`cd src/depth_bridge && uv run bridge.py`). |
| Opening the environment freezes the laptop / kills Studio (out of memory) | The depth bridge isn't running, so `/dev/video40-43` have no feed and Studio's camera listing (pynokhwa) hangs growing by GBs per second. Start the bridge first, and start Studio with `setup/studio.sh` (memory cap, so only Studio dies). |
| Bridge: "No RealSense with serial ..." | Camera unplugged, or a different D415: pass `--serial overhead=<serial>`. |
| Local training crashed the laptop | The Intel GPU shares system RAM; 5-camera training can exhaust it. Train on Modal. |
| `XPU device count is zero!` | Intel drivers not installed yet or no reboot since. Harmless for arm work. |
