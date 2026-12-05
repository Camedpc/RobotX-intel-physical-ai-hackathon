# Real-arm recordings (2026-12-05)

Copies of `real_out/<time>/` from the SO-101 runs, so the approach can be analysed and tuned on
another computer without the arm. Each folder has:

- `log_0.csv`: one row per control step: `t, phase, ex_px, ey_px` (pixel error, filtered), measured
  `tcp_x/y/z` (m, from the measured joints), `cam_tilt_deg`, `roll_deg`, `brick_yaw_deg`, and the
  commanded joints `cmd_*` (deg). An empty `ex_px` means no detection in that frame.
- `servo.mp4`: the wrist view with the detection overlay and the status text (1280x720).
- `result_0.json`: outcome, measured and model image Jacobians, mount check.

| Folder | Mode | Outcome | Notes |
|---|---|---|---|
| `20261205_180312` | dry run | return requested | first dry run, start view placed by hand (`--teach`) |
| `20261205_180716` | dry run | brick lost in CENTER | detector rejected the brick (solidity 0.78 threshold, since relaxed) |
| `20261205_180749` | dry run | brick lost in CENTER | same |
| `20261205_180813` | dry run | (no result file, Ctrl-C) | after the detector fix |
| `20261205_181010` | **real run 1** | brick lost in DESCEND | centred 150 → 3 px, then sagged to TCP 8.4–8.9 cm for a 10 cm target; brick moved ~180 px and the 80 px gate rejected it |
| `20261205_181140` | **real run 2** | stopped by user (S) | start TCP 15.1 cm instead of 16.0 (sag at the start pose) |

Both real runs were made **before** the gravity sag compensation and re-acquisition fixes
(`--sag-comp`, `--reacquire-after`, `--z-tol`), so those are still untested on the arm.

Quick look at a log:

```bash
uv run --with pandas --with matplotlib python -c "
import pandas as pd, matplotlib.pyplot as plt, sys
d = pd.read_csv('src/visual_servo/recordings/real_runs/20261205_181010/log_0.csv')
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
ax[0].plot(d.t - d.t[0], d.ex_px, label='ex'); ax[0].plot(d.t - d.t[0], d.ey_px, label='ey'); ax[0].legend(); ax[0].set_ylabel('px')
ax[1].plot(d.t - d.t[0], d.tcp_z * 100); ax[1].axhline(10, ls='--'); ax[1].set_ylabel('TCP z cm')
ax[2].plot(d.t - d.t[0], d.cam_tilt_deg); ax[2].set_ylabel('cam tilt deg'); ax[2].set_xlabel('s')
plt.savefig('run1.png'); print('run1.png')"
```
