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


def _sample_positions(rng, count, spawn) -> list[tuple[float, float]]:
    (x0, x1), (y0, y1), sep = spawn["x"], spawn["y"], spawn["min_separation"]
    for _ in range(1000):
        pts = [(rng.uniform(x0, x1), rng.uniform(y0, y1)) for _ in range(count)]
        if all(np.hypot(a[0] - b[0], a[1] - b[1]) >= sep for i, a in enumerate(pts) for b in pts[i + 1 :]):
            return pts
    raise RuntimeError("Spawn area too small for the bricks; enlarge spawn.x/y or lower min_separation")


def make_reset(layout: dict):
    names = [f"{b['name']}:joint" for b in layout["bricks"]]
    spawn = layout["spawn"]

    def reset(model, data, rng) -> None:
        import mujoco

        _paint_robot_white(model)
        for name, (x, y) in zip(names, _sample_positions(rng, len(names), spawn), strict=True):
            face = FACE_UP_QUATS[rng.integers(len(FACE_UP_QUATS))] if spawn["random_face_up"] else FACE_UP_QUATS[0]
            yaw = rng.uniform(0, 2 * np.pi)
            quat = _quat_mul((np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)), face)
            joint = model.joint(name)
            data.qpos[joint.qposadr[0] : joint.qposadr[0] + 7] = [x, y, DROP_Z, *quat]
            data.qvel[joint.dofadr[0] : joint.dofadr[0] + 6] = 0.0
        mujoco.mj_forward(model, data)

    return reset


def register() -> None:
    from physicalai_mujoco_plugin import scene_registry as reg

    if SCENE_ID in reg._SCENES or not SCENE_XML.exists():
        return
    layout = yaml.safe_load(LAYOUT.read_text())
    reg._SCENES[SCENE_ID] = reg.SceneConfig(
        scene_id=SCENE_ID,
        display_name="Lego table",
        description="Our hackathon table: Duplo bricks and three plates",
        # An absolute path: the registry joins it onto its own folder, which keeps it as is.
        scene_xml_relpath=str(SCENE_XML),
        free_joints=tuple(f"{b['name']}:joint" for b in layout["bricks"]),
        robots=("so101",),
        arm_counts=(1,),
    )
    reg._RESET_FUNCTIONS[SCENE_ID] = lambda _scene, _profile, _arms, _roots: make_reset(layout)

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
