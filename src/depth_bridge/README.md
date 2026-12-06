# Depth bridge: record RealSense depth in Physical AI Studio

Studio's RealSense driver can't record depth. This bridge reads both D415s with librealsense and republishes
them as four virtual USB cameras (v4l2loopback), which Studio records like any other camera:

| Studio camera | Device | Content |
| --- | --- | --- |
| `overhead` | /dev/video42 (`overhead_rgb`) | colour |
| `overhead_depth` | /dev/video40 | depth aligned to the colour image, colourised |
| `side` | /dev/video43 (`side_rgb`) | colour |
| `side_depth` | /dev/video41 | depth aligned to the colour image, colourised |

Depth is colourised with `src/sim/depth_color.colorize` and each camera's `near`/`far` from
`src/sim/layout.yaml`, so real and simulated depth images match. Colour and depth come from the same
frameset, so they stay in sync. Measured: ~29 fps per camera on the Core Ultra X9 laptop.

## Why colour also goes through the bridge

librealsense locks **all** video nodes of a D415 while it streams. With the bridge reading depth, Studio's
USB cameras on the D415 colour nodes go *Offline*. So the bridge streams colour too, and Studio's
`overhead`/`side` cameras point at the virtual colour devices.

## Setup (once per laptop)

```bash
sudo apt install v4l2loopback-dkms      # if `modinfo v4l2loopback` fails
bash setup_loopback.sh                  # creates /dev/video40-43, persists across reboots
uv sync
```

`setup_loopback.sh` writes `/etc/modprobe.d/robotx-depth.conf`, loads the module at boot, and adds a udev
rule so the `video` group can open the devices. Stop the bridge and close Studio camera views before
rerunning it, or the module can't reload.

## Run (every session, before opening Studio)

```bash
uv run bridge.py            # prints fps every 10 s; Ctrl+C to stop
uv run bridge.py --preview  # save colour + depth PNGs to preview/ and exit (check alignment/range)
```

Cameras are matched by serial number (`DEFAULT_SERIALS` in `bridge.py`), so replugging into another
USB port is fine. For a different D415, pass `--serial overhead=<serial>` (the error lists connected serials).

In Studio, add each device as a **USB camera**, 640x480 @ 30, named as in the table, and add all of them to
the environment. Recorded datasets then contain `overhead_depth`/`side_depth` as normal image streams.

## Gotchas

- The D415 can't see closer than ~0.3 m; anything nearer is black. Keep each camera far enough from the table.
- Black areas also show where the camera sees nothing (shiny or dark surfaces, shadows of the projector).
- If Studio shows the cameras *Offline*, the bridge isn't running.
- If a D415 drops off USB, the bridge keeps sending its last frame with a **red border** and reconnects by
  itself (it prints `reconnecting` / `reconnected`). A red border while recording means that episode is bad:
  delete it and check the camera's cable.
