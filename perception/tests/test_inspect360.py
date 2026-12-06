"""The 360 inspection tracker, on outlines rendered from a known brick pose and a known wrist rotation."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from perception.inspect360 import BRICK, Camera, OrbitFit, fit_orbit, rotation_phase
from perception.inspect360.model import EDGES, FACE_CORNERS, FACES
from perception.inspect360.orbit import Outline, model_hull, signed_distance
from perception.inspect360.segment import Blob
from perception.inspect360.track import face_roles, visibility


def _truth() -> OrbitFit:
    axis = np.array([0.04, -0.5, 0.86])
    R0 = Rotation.from_euler("xyz", [115, 10, 30], degrees=True)
    return OrbitFit(R0.as_rotvec(), np.array([8.0, -14.0, 150.0]), axis / np.linalg.norm(axis),
                    np.array([-6.0, 83.0, 0.0]), np.radians(1.8), roll0=0.0)


def _outlines(cam: Camera, truth: OrbitFit, rolls) -> list[Outline]:
    out = []
    for roll in rolls:
        hull = model_hull(cam, *truth.pose(roll))
        out.append(Outline(float(roll), Blob(hull, hull.mean(0), 0.0, False, np.zeros(2))))
    return out


def test_rotation_phase_is_where_only_the_roll_moves():
    s = np.zeros((300, 6))
    s[:100, 1] = np.linspace(-90, 0, 100)           # the arm comes down
    s[100:250, 4] = np.linspace(-93, 94, 150)       # the wrist turns
    s[:100, 4] = -93
    s[250:, 4] = 94
    s[250:, 1] = np.linspace(0, -90, 50)            # the arm goes back up
    a, b = rotation_phase(s)
    assert 95 <= a <= 100 and 249 <= b <= 252


def test_signed_distance_sign_and_size():
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    d = signed_distance(np.array([[5, 5], [5, -3], [12, 5]], float), square)
    assert d == pytest.approx([-5, 3, 2])


def test_fit_recovers_the_corners_all_the_way_round():
    cam = Camera.wrist_640x480()
    truth = _truth()
    fit = fit_orbit(cam, _outlines(cam, truth, np.linspace(-93, 94, 60)))
    assert fit.cost < 1.0
    quarter = [Rotation.from_euler("z", q, degrees=True).as_matrix() for q in (0, 90, 180, 270)]
    for roll in (-90, -40, 0, 50, 94):
        R, t = fit.pose(roll)
        Rt, tt = truth.pose(roll)
        want = cam.project(BRICK.corners @ Rt.T + tt)
        # A 2x2 brick looks the same every quarter turn about its stud axis: any of the four namings is right.
        err = min(np.abs(cam.project(BRICK.corners @ (R @ q).T + t) - want).max() for q in quarter)
        assert err < 2.5, f"roll {roll}: corners off by {err:.1f} px"
        # ...but the stud face must be the stud face.
        assert (R[:, 2] @ Rt[:, 2]) > 0.98


def test_faces_keep_their_names_and_three_at_most_are_visible():
    truth = _truth()
    seen = set()
    for roll in np.linspace(-93, 94, 40):
        faces, edges, corners = visibility(*truth.pose(roll))
        assert 1 <= len(faces) <= 3
        assert set(faces) <= set(FACES)
        assert all(any(set(EDGES[e]) <= set(FACE_CORNERS[f]) for f in faces) for e in edges)
        assert len(corners) in (4, 6, 7)
        seen |= set(faces)
    assert len(seen) >= 4       # the rotation shows the brick from several sides


def test_roles_put_the_face_towards_the_camera_on_top():
    R = np.eye(3)                                   # brick axes = camera axes
    roles = face_roles([(R, np.array([0.0, 0.0, 150.0]))])
    assert roles["hollow"] == "dessus" and roles["studs"] == "dessous"   # -z of the brick faces the camera
    assert sorted(v for v in roles.values()) == ["cote"] * 4 + ["dessous", "dessus"]
