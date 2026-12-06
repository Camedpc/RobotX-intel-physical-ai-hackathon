"""Render a synthetic Anomalib dataset of Duplo bricks with MuJoCo.

    uv run anomaly_data.py --out ../anomaly/data/sim_bricks --good 350 --good-test 150 --per-defect 60
    uv run anomaly_data.py --out ../anomaly/data/sim_2x2_red --sizes 2x2 --colors red --studs-up

Each image is one brick, framed as if cropped from a camera frame around the detected brick.
Varies size (1x2, 2x2, 2x3, 2x4, 2x2 tall), colour, orientation (studs up or on a side, any yaw),
camera angle/distance, lighting and table shade.

Defects (missing_stud, chipped_corner, scratch, crack, stain) sit on the stud face, and the camera
always sees that face, so no "defect" image hides its defect. Studs-down bricks are left out for
the same reason: the rotation step is what shows the robot their other faces.

Output: <out>/good/ (training), <out>/good_test/ and <out>/defect/<type>_NNNN.png, the layout
train.py reads. PatchCore keeps every training patch on the GPU: ~350 images fit in 8 GB.
"""

import argparse
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

PITCH = 0.016
GAP = 0.0002
H_UNIT = 0.0192
STUD_R = 0.0047
STUD_HH = 0.0022
SIZES = {"1x2": (1, 2, 1), "2x2": (2, 2, 1), "2x3": (2, 3, 1), "2x4": (2, 4, 1), "2x2_tall": (2, 2, 2)}
COLORS = {
    "red": (0.80, 0.07, 0.07),
    "blue": (0.05, 0.33, 0.80),
    "yellow": (0.98, 0.80, 0.05),
    "green": (0.05, 0.55, 0.20),
    "white": (0.92, 0.92, 0.90),
    "orange": (0.95, 0.45, 0.05),
}
DEFECTS = ("missing_stud", "chipped_corner", "scratch", "crack", "stain")
VISUAL = 'contype="0" conaffinity="0" mass="0"'


def fmt(values) -> str:
    return " ".join(f"{v:.5f}" for v in values)


def box(center, half, rgba, extra="") -> str:
    return f'<geom type="box" pos="{fmt(center)}" size="{fmt(half)}" rgba="{rgba}" {extra}/>'


def body_geoms(rng, size, rgba, defect) -> list[str]:
    """Geoms of one brick in its own frame (centre at origin, studs along +z)."""
    nx, ny, nh = SIZES[size]
    hx, hy, hh = nx * PITCH / 2 - GAP, ny * PITCH / 2 - GAP, nh * H_UNIT / 2
    geoms = []

    if defect == "chipped_corner":
        c = rng.uniform(0.006, 0.010)
        sx, sy = rng.choice([-1, 1]), rng.choice([-1, 1])
        geoms.append(box((0, 0, -c / 2), (hx, hy, hh - c / 2), rgba))
        # Top slab of height c minus the corner square at (sx, sy): a strip without the corner's
        # y-band, then the y-band without the corner.
        geoms.append(box((0, -sy * c / 2, hh - c / 2), (hx, hy - c / 2, c / 2), rgba))
        geoms.append(box((-sx * c / 2, sy * (hy - c / 2), hh - c / 2), (hx - c / 2, c / 2, c / 2), rgba))
    else:
        geoms.append(box((0, 0, 0), (hx, hy, hh), rgba))

    studs = [((i - (nx - 1) / 2) * PITCH, (j - (ny - 1) / 2) * PITCH) for i in range(nx) for j in range(ny)]
    missing = rng.integers(len(studs)) if defect == "missing_stud" else -1
    for k, (x, y) in enumerate(studs):
        if k != missing:
            geoms.append(f'<geom type="cylinder" pos="{fmt((x, y, hh + STUD_HH))}" size="{STUD_R} {STUD_HH}" rgba="{rgba}"/>')

    top = hh + 0.0002
    px, py = rng.uniform(-hx * 0.8, hx * 0.8), rng.uniform(-hy * 0.8, hy * 0.8)
    yaw = rng.uniform(0, math.pi)
    if defect == "scratch":
        shade = rng.uniform(0.85, 1.0)
        geoms.append(
            f'<geom type="box" pos="{fmt((px, py, top))}" size="{rng.uniform(0.004, 0.009):.5f} 0.0005 0.0003" '
            f'euler="0 0 {yaw:.3f}" rgba="{shade} {shade} {shade} 1" {VISUAL}/>'
        )
    elif defect == "crack":
        # From a random edge inward, dark and thin.
        ex = rng.choice([-1, 1]) * hx
        length = rng.uniform(0.005, 0.011)
        geoms.append(
            f'<geom type="box" pos="{fmt((ex - np.sign(ex) * length / 2, py, top))}" size="{length / 2:.5f} 0.0004 0.0003" '
            f'euler="0 0 {rng.uniform(-0.5, 0.5):.3f}" rgba="0.05 0.05 0.05 1" {VISUAL}/>'
        )
    elif defect == "stain":
        color = COLORS_STAIN[rng.integers(len(COLORS_STAIN))]
        geoms.append(
            f'<geom type="cylinder" pos="{fmt((px, py, top))}" size="{rng.uniform(0.003, 0.007):.5f} 0.0002" '
            f'rgba="{fmt(color)} 1" {VISUAL}/>'
        )
    return geoms, (hx, hy, hh)


COLORS_STAIN = ((0.35, 0.22, 0.10), (0.10, 0.10, 0.10), (0.95, 0.95, 0.95))


def scene_xml(rng, geoms, quat, rest_z) -> str:
    table = rng.uniform(0.70, 0.92)
    light_dir = (rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), -1)
    light = rng.uniform(0.35, 0.65)
    return f"""<mujoco>
  <visual>
    <headlight diffuse="{rng.uniform(0.2, 0.4):.3f} {0.3:.3f} 0.3" ambient="{rng.uniform(0.2, 0.35):.3f} 0.28 0.28" specular="0 0 0"/>
    <quality shadowsize="2048" offsamples="8"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="{fmt([rng.uniform(0.75, 0.95)] * 3)}" rgb2="{fmt([rng.uniform(0.45, 0.7)] * 3)}" width="64" height="384"/>
  </asset>
  <worldbody>
    <light pos="{fmt(-np.array(light_dir) * 1.5)}" dir="{fmt(light_dir)}" diffuse="{light:.3f} {light:.3f} {light:.3f}" castshadow="true"/>
    <geom type="plane" size="1 1 0.01" rgba="{table:.3f} {table:.3f} {table * rng.uniform(0.97, 1.03):.3f} 1"/>
    <body name="brick" pos="0 0 {rest_z:.5f}" quat="{fmt(quat)}">
      {chr(10).join(geoms)}
    </body>
  </worldbody>
</mujoco>"""


def quat_mul(a, b) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def axis_quat(axis, angle) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_axisAngle2Quat(out, np.asarray(axis, float), angle)
    return out


def sample_pose(rng, half, studs_up_only=False):
    """Studs up (half the time) or lying on one of the 4 sides; returns (quat, rest_z, stud_dir_world)."""
    hx, hy, hh = half
    yaw = axis_quat((0, 0, 1), rng.uniform(0, 2 * math.pi))
    if studs_up_only or rng.random() < 0.5:
        tilt, rest = np.array([1.0, 0, 0, 0]), hh
    else:
        axis, rest = ((1, 0, 0), hy) if rng.random() < 0.5 else ((0, 1, 0), hx)
        tilt = axis_quat(axis, rng.choice([-1, 1]) * math.pi / 2)
    quat = quat_mul(yaw, tilt)
    stud_dir = np.zeros(3)
    mujoco.mju_rotVecQuat(stud_dir, np.array([0.0, 0, 1]), quat)
    return quat, rest, stud_dir


def render_one(rng, defect, size_px, sizes=tuple(SIZES), colors=tuple(COLORS), studs_up_only=False) -> np.ndarray:
    size = sizes[rng.integers(len(sizes))]
    rgba = f"{fmt(COLORS[colors[rng.integers(len(colors))]])} 1"
    geoms, half = body_geoms(rng, size, rgba, defect)
    quat, rest_z, stud_dir = sample_pose(rng, half, studs_up_only)

    model = mujoco.MjModel.from_xml_string(scene_xml(rng, geoms, quat, rest_z))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), rest_z)
    extent = 2 * max(half[0], half[1], half[2] + STUD_HH)
    cam.distance = extent * rng.uniform(2.0, 2.7)
    if stud_dir[2] > 0.5:  # studs up: any side, looking down
        cam.azimuth = rng.uniform(0, 360)
        cam.elevation = -rng.uniform(35, 75)
    else:  # on a side: stand on the stud side so the stud face is in view
        # The camera sits at lookat - distance * forward, so forward = -stud_dir puts it on the stud side.
        cam.azimuth = math.degrees(math.atan2(-stud_dir[1], -stud_dir[0])) + rng.uniform(-45, 45)
        cam.elevation = -rng.uniform(20, 50)

    with mujoco.Renderer(model, size_px, size_px) as renderer:
        renderer.update_scene(data, camera=cam)
        return renderer.render()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent.parent / "anomaly" / "data" / "sim_bricks")
    parser.add_argument("--good", type=int, default=350, help="Good training images")
    parser.add_argument("--good-test", type=int, default=150, help="Good test images")
    parser.add_argument("--per-defect", type=int, default=60)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    # Narrower sets: fewer kinds of "normal" for the model to learn.
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--colors", nargs="+", choices=COLORS, default=list(COLORS))
    parser.add_argument("--studs-up", action="store_true", help="Only studs-up bricks")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    jobs = [("good", None, args.good), ("good_test", None, args.good_test)]
    jobs += [("defect", d, args.per_defect) for d in DEFECTS]
    for folder, defect, count in jobs:
        (args.out / folder).mkdir(parents=True, exist_ok=True)
        prefix = defect or folder
        for i in range(count):
            img = render_one(rng, defect, args.size, args.sizes, args.colors, args.studs_up)
            cv2.imwrite(str(args.out / folder / f"{prefix}_{i:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"{prefix}: {count}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
