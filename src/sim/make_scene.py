"""Generate the MuJoCo scene XML of our table from layout.yaml.

    uv run make_scene.py [--layout layout.yaml] [--out scenes/lego_table.xml]

The SO-101 is not in the file: the Physical AI MuJoCo plugin attaches it at the
``robot_mount`` frame when the simulation starts.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import yaml

# Duplo 2x2 brick: 31.7 mm square, 19.2 mm tall, studs 9.4 mm wide x 4.4 mm tall on a 16 mm pitch.
BRICK_HALF = 0.03175 / 2
BRICK_HALF_H = 0.0192 / 2
STUD_R = 0.0047
STUD_HALF_H = 0.0022
STUD_OFFSET = 0.008
BRICK_MASS = 0.007
BRICK_FRICTION = "1.0 0.005 0.0001"
CHIP = 0.008
"""Edge length of the cube missing from a chipped corner."""
RIM_SEGMENTS = 48


def fmt(values) -> str:
    return " ".join(f"{v:.5g}" for v in values)


def look_at_xyaxes(pos, target) -> list[float]:
    """MuJoCo camera axes for a camera at *pos* looking at *target* with world z up."""
    forward = np.asarray(target, float) - np.asarray(pos, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return [*right, *up]


def plate_xml(plate: dict, radius: float, rim_h: float) -> str:
    x, y = plate["pos"]
    rgba = fmt(plate["rgba"])
    seg_len = math.pi * radius / RIM_SEGMENTS * 1.08  # half length, slight overlap
    lines = [
        f'    <body name="{plate["name"]}" pos="{x:.4f} {y:.4f} 0">',
        f'      <geom name="{plate["name"]}_base" type="cylinder" size="{radius:.4f} 0.0015" pos="0 0 0.0015" rgba="{rgba}"/>',
    ]
    for i in range(RIM_SEGMENTS):
        a = 2 * math.pi * i / RIM_SEGMENTS
        lines.append(
            f'      <geom type="box" size="0.002 {seg_len:.4f} {rim_h / 2:.4f}" '
            f'pos="{radius * math.cos(a):.4f} {radius * math.sin(a):.4f} {rim_h / 2:.4f}" '
            f'euler="0 0 {a:.4f}" rgba="{rgba}"/>'
        )
    lines.append("    </body>")
    return "\n".join(lines)


def brick_xml(brick: dict, index: int) -> str:
    name, defect = brick["name"], brick.get("defect", "none")
    rgba = fmt(brick["rgba"])
    solid = f'rgba="{rgba}" friction="{BRICK_FRICTION}"'
    h, hh = BRICK_HALF, BRICK_HALF_H
    # Parked off the table, out of every camera view; the reset places the bricks it uses.
    lines = [
        f'    <body name="{name}" pos="{-0.3 - 0.05 * index:.3f} 1.5 {hh:.4f}">',
        f'      <joint type="free" name="{name}:joint"/>',
    ]

    if defect == "chipped_corner":
        # Full brick minus a CHIP-sized cube at the top (+x, +y) corner: a lower slab and two upper boxes.
        lower_hh = hh - CHIP / 2
        lines += [
            f'      <geom type="box" size="{h} {h} {lower_hh:.5f}" pos="0 0 {-CHIP / 2:.5f}" mass="{BRICK_MASS * 0.8}" {solid}/>',
            f'      <geom type="box" size="{h - CHIP / 2:.5f} {h} {CHIP / 2}" pos="{-CHIP / 2:.5f} 0 {hh - CHIP / 2:.5f}" mass="{BRICK_MASS * 0.15}" {solid}/>',
            f'      <geom type="box" size="{CHIP / 2} {h - CHIP / 2:.5f} {CHIP / 2}" pos="{h - CHIP / 2:.5f} {-CHIP / 2:.5f} {hh - CHIP / 2:.5f}" mass="{BRICK_MASS * 0.05}" {solid}/>',
        ]
    else:
        lines.append(f'      <geom type="box" size="{h} {h} {hh}" mass="{BRICK_MASS}" {solid}/>')

    for k, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        if defect == "missing_stud" and k == 3:
            continue
        lines.append(
            f'      <geom type="cylinder" size="{STUD_R} {STUD_HALF_H}" '
            f'pos="{sx * STUD_OFFSET} {sy * STUD_OFFSET} {hh + STUD_HALF_H:.5f}" mass="0.0002" {solid}/>'
        )

    # Surface defects are visual only (no collision), slightly proud of the face.
    visual = 'contype="0" conaffinity="0" mass="0"'
    if defect == "scratch":
        lines.append(f'      <geom type="box" size="0.012 0.0006 0.0003" pos="0 0 {hh + 0.0002:.5f}" euler="0 0 0.6" rgba="0.95 0.95 0.95 1" {visual}/>')
        lines.append(f'      <geom type="box" size="0.0003 0.010 0.0006" pos="{h + 0.0002:.5f} 0 0" euler="0.4 0 0" rgba="0.95 0.95 0.95 1" {visual}/>')
    elif defect == "crack":
        lines.append(f'      <geom type="box" size="0.0003 0.0005 {hh * 0.8:.5f}" pos="{h + 0.0002:.5f} 0.004 0" euler="0.25 0 0" rgba="0.08 0.08 0.08 1" {visual}/>')
    elif defect == "stain":
        lines.append(f'      <geom type="cylinder" size="0.006 0.0002" pos="0.004 -0.005 {hh + 0.0001:.5f}" rgba="0.35 0.25 0.12 1" {visual}/>')
    elif defect not in ("none", "missing_stud", "chipped_corner"):
        raise SystemExit(f"Unknown defect {defect!r} on {name}")

    lines.append("    </body>")
    return "\n".join(lines)


def camera_xml(name: str, cam: dict) -> str:
    return (
        f'    <camera name="{name}" mode="fixed" pos="{fmt(cam["pos"])}" '
        f'xyaxes="{fmt(look_at_xyaxes(cam["pos"], cam["look_at"]))}" fovy="{cam["fovy"]}"/>'
    )


def build(layout: dict) -> str:
    table_rgba = fmt(layout["table"]["rgba"])
    parts = [
        '<?xml version="1.0"?>',
        "<!-- Generated by make_scene.py from layout.yaml: edit those, not this file. -->",
        '<mujoco model="lego_table">',
        '  <compiler angle="radian" autolimits="true"/>',
        '  <option integrator="implicitfast" timestep="0.002" cone="elliptic" iterations="10" ls_iterations="50" impratio="10"/>',
        "  <visual>",
        '    <headlight diffuse="0.25 0.25 0.25" ambient="0.25 0.25 0.25" specular="0 0 0"/>',
        '    <quality shadowsize="4096" offsamples="8"/>',
        "  </visual>",
        '  <default><geom condim="4"/></default>',
        "  <asset>",
        '    <texture type="skybox" builtin="gradient" rgb1="0.9 0.9 0.92" rgb2="0.6 0.6 0.65" width="256" height="1536"/>',
        "  </asset>",
        "  <worldbody>",
        '    <light pos="0.3 -0.3 1.6" dir="-0.1 0.2 -1" diffuse="0.35 0.35 0.35" castshadow="true"/>',
        '    <light pos="0 0 2.5" dir="0 0 -1" directional="true" diffuse="0.25 0.25 0.25" castshadow="false"/>',
        f'    <geom name="table" type="plane" size="0 0 0.01" rgba="{table_rgba}" friction="0.6 0.005 0.0001"/>',
        '    <frame name="robot_mount"/>',
    ]
    parts += [plate_xml(p, layout["plate_radius"], layout["plate_rim_height"]) for p in layout["plates"]]
    parts += [brick_xml(b, i) for i, b in enumerate(layout["bricks"])]
    parts += [camera_xml(n, c) for n, c in layout["cameras"].items()]
    # A depth stream is a second camera at the same pose (depth aligned to colour, as on the RealSense).
    parts += [camera_xml(f"{n}_depth", c) for n, c in layout["cameras"].items() if "depth" in c]
    parts += ["  </worldbody>", "</mujoco>", ""]
    return "\n".join(parts)


def main() -> None:
    here = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", type=Path, default=here / "layout.yaml")
    parser.add_argument("--out", type=Path, default=here / "scenes" / "lego_table.xml")
    args = parser.parse_args()

    layout = yaml.safe_load(args.layout.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build(layout))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
