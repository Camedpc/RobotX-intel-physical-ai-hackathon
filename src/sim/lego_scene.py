"""Register the ``lego_table`` scene with the Physical AI MuJoCo plugin.

The plugin keeps its scenes in a fixed registry and runs the physics in a separate worker
process, so this module is imported in every Python process of this venv through
``lego_scene.pth`` (installed by run_sim.py). It is pinned to physicalai-mujoco-plugin 0.6.x,
whose private ``_SCENES`` / ``_RESET_FUNCTIONS`` tables it extends.
"""

from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
LAYOUT = HERE / "layout.yaml"
SCENE_XML = HERE / "scenes" / "lego_table.xml"
SCENE_ID = "lego_table"

# Rotations that put each of the brick's 6 faces up, as (w, x, y, z) quaternions.
_S = 0.5**0.5
FACE_UP_QUATS = (
    (1.0, 0.0, 0.0, 0.0),  # studs up
    (0.0, 1.0, 0.0, 0.0),  # studs down
    (_S, _S, 0.0, 0.0),  # on a side
    (_S, -_S, 0.0, 0.0),
    (_S, 0.0, _S, 0.0),
    (_S, 0.0, -_S, 0.0),
)
DROP_Z = 0.025
"""Spawn height above the table; any face-up orientation clears it and settles in a few steps."""
PLATE_TOP = 0.003
"""Height of the plate base, which make_scene.py builds 3 mm thick."""


def _quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


ROBOT_WHITE = (0.93, 0.93, 0.91, 1.0)


def _paint_robot_white(model) -> None:
    """Our SO-101 is printed in white; Menagerie's is yellow. Recolour the yellow parts only."""
    for rgba in (model.mat_rgba, model.geom_rgba):
        r, g, b = rgba[:, 0], rgba[:, 1], rgba[:, 2]
        yellow = (r > 0.7) & (g > 0.5) & (b < 0.35)
        rgba[yellow] = ROBOT_WHITE


def _sample_on_plate(rng, count, centre, radius, sep) -> list[tuple[float, float]]:
    """*count* points inside a circle, at least *sep* apart."""
    for _ in range(1000):
        r = radius * np.sqrt(rng.uniform(0, 1, count))
        a = rng.uniform(0, 2 * np.pi, count)
        pts = list(zip(centre[0] + r * np.cos(a), centre[1] + r * np.sin(a), strict=True))
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) >= sep for i, p in enumerate(pts) for q in pts[i + 1 :]):
            return pts
    raise RuntimeError("Source plate too small for the bricks; lower spawn.count, edge_margin or min_separation")


def make_reset(layout: dict, task: str):
    """Reset for *task*: "pick" (bricks on the source plate) or "rotate" (one on the inspection spot)."""
    names = [f"{b['name']}:joint" for b in layout["bricks"]]
    spawn = layout["spawn"]
    plates = {p["name"]: p["pos"] for p in layout["plates"]}
    source = plates[layout["source_plate"]]
    radius = layout["plate_radius"] - spawn["edge_margin"]
    spot = layout["inspection_spot"]

    def place(model, data, rng, name, x, y, z) -> None:
        face = FACE_UP_QUATS[rng.integers(len(FACE_UP_QUATS))] if spawn["random_face_up"] else FACE_UP_QUATS[0]
        yaw = rng.uniform(0, 2 * np.pi)
        quat = _quat_mul((np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)), face)
        joint = model.joint(name)
        data.qpos[joint.qposadr[0] : joint.qposadr[0] + 7] = [x, y, z, *quat]
        data.qvel[joint.dofadr[0] : joint.dofadr[0] + 6] = 0.0

    def reset(model, data, rng) -> None:
        import mujoco

        _paint_robot_white(model)
        order = rng.permutation(len(names))
        lo, hi = spawn["count"]
        on_plate = int(rng.integers(lo, min(hi, len(names)) + 1))
        if task == "rotate":
            j = spawn["spot_jitter"]
            place(model, data, rng, names[order[0]], spot[0] + rng.uniform(-j, j), spot[1] + rng.uniform(-j, j), DROP_Z)
            order = order[1:]
            on_plate = min(on_plate, len(order))
        pts = _sample_on_plate(rng, on_plate, source, radius, spawn["min_separation"])
        for i, (x, y) in zip(order, pts):
            place(model, data, rng, names[i], x, y, PLATE_TOP + DROP_Z)
        for i in order[on_plate:]:  # park unused bricks off the table, where make_scene put them
            joint = model.joint(names[i])
            adr = joint.qposadr[0]
            data.qpos[adr : adr + 7] = model.qpos0[adr : adr + 7]
            data.qvel[joint.dofadr[0] : joint.dofadr[0] + 6] = 0.0
        mujoco.mj_forward(model, data)

    return reset


SCENES = {
    # scene id: (task, display name, description)
    SCENE_ID: ("pick", "Lego table", "Bricks on the source plate: pick one and drop it on the inspection spot"),
    f"{SCENE_ID}_rotate": ("rotate", "Lego table (rotate)", "One brick on the inspection spot, random face up"),
}


def register() -> None:
    from physicalai_mujoco_plugin import scene_registry as reg

    if SCENE_ID in reg._SCENES or not SCENE_XML.exists():
        return
    layout = yaml.safe_load(LAYOUT.read_text())
    for scene_id, (task, display_name, description) in SCENES.items():
        reg._SCENES[scene_id] = reg.SceneConfig(
            scene_id=scene_id,
            display_name=display_name,
            description=description,
            # An absolute path: the registry joins it onto its own folder, which keeps it as is.
            scene_xml_relpath=str(SCENE_XML),
            free_joints=tuple(f"{b['name']}:joint" for b in layout["bricks"]),
            robots=("so101",),
            arm_counts=(1,),
        )
        reg._RESET_FUNCTIONS[scene_id] = lambda _s, _p, _a, _r, task=task: make_reset(layout, task)

    # The plugin streams only the robot's cameras plus "overview"/"chase"; add our scene cameras.
    from physicalai_mujoco_plugin import robot
    from physicalai_mujoco_plugin.cameras import CameraConfig

    plugin_default_cameras = robot.default_cameras
    scene_cameras = list(layout["cameras"])
    depth_cameras = {f"{n}_depth": c["depth"] for n, c in layout["cameras"].items() if "depth" in c}
    scene_cameras += list(depth_cameras)

    def default_cameras(sim):
        configs = plugin_default_cameras(sim)
        names = {c.name for c in configs}
        cam_names = {sim.model.camera(i).name for i in range(sim.model.ncam)}
        return configs + [CameraConfig(name=n) for n in scene_cameras if n in cam_names and n not in names]

    robot.default_cameras = default_cameras

    # Depth cameras: their renderer renders depth, made RealSense-like and colourised, so the
    # plugin streams them like any colour camera.
    from physicalai_mujoco_plugin.cameras import CameraService

    plugin_create_renderers = CameraService._create_renderers

    def create_renderers(self, renderers, model):
        plugin_create_renderers(self, renderers, model)
        with self._lock:
            for name, settings in depth_cameras.items():
                if name in renderers:
                    renderers[name] = _DepthRenderer(renderers[name], settings)

    CameraService._create_renderers = create_renderers


class _DepthRenderer:
    """Wrap a ``mujoco.Renderer`` so ``render()`` returns colourised RealSense-like depth."""

    def __init__(self, renderer, settings: dict) -> None:
        from depth_color import colorize, realsense_like

        self._renderer = renderer
        self._settings = settings
        self._colorize, self._realsense_like = colorize, realsense_like
        self._rng = np.random.default_rng()
        renderer.enable_depth_rendering()

    def update_scene(self, *args, **kwargs) -> None:
        self._renderer.update_scene(*args, **kwargs)

    def render(self) -> np.ndarray:
        s = self._settings
        depth = self._realsense_like(self._renderer.render(), self._rng, s["noise_std"], s["edge_jump"])
        return self._colorize(depth, s["near"], s["far"])

    def close(self) -> None:
        self._renderer.close()


try:
    register()
except ImportError:
    pass
