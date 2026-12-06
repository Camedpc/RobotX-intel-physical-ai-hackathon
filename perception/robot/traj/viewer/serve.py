r"""Local viewer for the simulated wrist-camera trajectories. Reads outputs/traj/ only; never talks to the arm or the camera.

    python perception/robot/traj/viewer/serve.py          then open http://127.0.0.1:8795/

Endpoints (all GET, JSON):
    /api/methods            every folder of outputs/traj/ (listed at each request), with its bench summary and rows
    /api/bench/NAME         outputs/traj/NAME/bench.json
    /api/plan/NAME/I        outputs/traj/NAME/plan_I.json
    /api/model              the SO-101 as drawn in the 3D view: the URDF chain and its link meshes, simplified (built once)
"""
import base64, json, os, re, sys, threading
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TRAJ = REPO / "outputs" / "traj"
URDF = HERE.parents[1] / "kin" / "src" / "camera_calib" / "so101_new_calib.urdf"
HANDEYE = HERE.parents[1] / "handeye.json"
CODE = REPO.parent                                       # the folder holding the sibling checkouts
MESH_DIRS = [Path(p) for p in os.environ.get("SO101_MESH_DIR", "").split(os.pathsep) if p] + [
    URDF.parent / "assets",
    CODE / "RobotX-intel-physical-ai-hackathon-dev" / "sim" / "robotx_sim" / "assets" / "so101" / "assets",
    CODE / "ext" / "mujoco_menagerie" / "robotstudio_so101" / "assets",
    CODE / "robotx-twin" / "src" / "sim" / "export" / "lego_table" / "assets"]
HOST, PORT = "127.0.0.1", 8795
NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
CELL = 0.0012                                            # m: mesh vertices closer than this are merged, to keep the page light
TCP_IN_GRIPPER = [12.0, -0.22, -98.13]                   # mm, as in so101_kin.py


def read_json(path):
    try: return json.loads(path.read_text())
    except (OSError, ValueError): return None           # missing, or being written right now


def methods():
    out = []
    if not TRAJ.is_dir(): return out
    for d in sorted(TRAJ.iterdir()):
        if not d.is_dir() or not NAME.match(d.name): continue
        plans = sorted(int(m.group(1)) for m in (re.match(r"^plan_(\d+)\.json$", f.name) for f in d.iterdir()) if m)
        b = read_json(d / "bench.json") or {}
        if not plans and not b: continue
        out.append(dict(name=d.name, summary=b.get("summary"), rows=b.get("rows", []), plans=plans,
                        mtime=max((f.stat().st_mtime for f in d.iterdir()), default=0)))
    return out


# ---- the arm model -------------------------------------------------------------------------------------------------
def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def origin(e):
    T = np.eye(4)
    if e is not None:
        T[:3, :3] = rpy(*[float(v) for v in e.get("rpy", "0 0 0").split()]); T[:3, 3] = [float(v) for v in e.get("xyz", "0 0 0").split()]
    return T


def load_stl(path):
    raw = path.read_bytes(); n = int(np.frombuffer(raw[80:84], "<u4")[0])
    if len(raw) != 84 + 50 * n: return None             # not a binary STL
    rec = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)
    return rec["v"].astype(np.float64)                  # (n, 3, 3)


def simplify(tri, cell):
    """Merge the vertices that fall in the same small cube, drop the triangles that collapse."""
    v = tri.reshape(-1, 3); key = np.round(v / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.reshape(-1)
    cnt = np.bincount(inv); cen = np.stack([np.bincount(inv, v[:, k]) / cnt for k in range(3)], 1)
    f = inv.reshape(-1, 3); f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, keep = np.unique(np.sort(f, 1), axis=0, return_index=True)
    return cen[f[np.sort(keep)]]


def find_mesh(name):
    for d in MESH_DIRS:
        if (d / name).is_file(): return d / name
    return None


_model, _lock = None, threading.Lock()
def model():
    global _model
    with _lock:
        if _model is None: _model = build_model()
        return _model


def build_model():
    root = ET.parse(URDF).getroot(); joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    links, index, used, missing, ntri, cache = [], {}, set(), set(), 0, {}
    todo = ["base_link"]
    while todo:                                           # parents before children
        name = todo.pop(0); L = root.find(f"link[@name='{name}']"); j = joints.get(name); parts = {}
        for vis in L.findall("visual"):
            m = vis.find("geometry/mesh")
            if m is None: continue
            fn = Path(m.get("filename")).name; path = find_mesh(fn)
            if path is None: missing.add(fn); continue
            if fn not in cache:
                t = load_stl(path); cache[fn] = None if t is None else simplify(t, CELL)
            t = cache[fn]
            if t is None: missing.add(fn); continue
            used.add(str(path.parent)); T = origin(vis.find("origin")); sc = [float(v) for v in m.get("scale", "1 1 1").split()]
            w = (t * sc) @ T[:3, :3].T + T[:3, 3]
            parts.setdefault("motor" if "sts3215" in fn else "printed", []).append(w)
        out = []
        for kind, ws in parts.items():
            a = (np.concatenate(ws) * 1000).astype("<f4"); ntri += len(a)
            out.append(dict(kind=kind, tris=len(a), b64=base64.b64encode(a.tobytes()).decode()))
        T = origin(j.find("origin")) if j is not None else np.eye(4); T[:3, 3] *= 1000
        moving = j is not None and j.get("type") in ("revolute", "continuous")
        index[name] = len(links)
        links.append(dict(name=name, parent=index[j.find("parent").get("link")] if j is not None else -1, joint=j.get("name") if moving else None,
                          origin=T.round(6).tolist(), axis=[float(v) for v in j.find("axis").get("xyz").split()] if moving else None, parts=out))
        todo += [c for c, jj in joints.items() if jj.find("parent").get("link") == name]
    he = read_json(HANDEYE); T_gc = np.array(he["T_gripper_camera"]["matrix"]) if he else None
    if T_gc is not None: T_gc[:3, 3] *= 1000
    return dict(links=links, triangles=ntri, mesh_dirs=sorted(used), missing=sorted(missing), urdf=str(URDF),
                joints=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], tcp_in_gripper=TCP_IN_GRIPPER,
                T_gripper_camera=T_gc.round(5).tolist() if T_gc is not None else None)


# ---- http ----------------------------------------------------------------------------------------------------------
class H(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes): body = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def file(self, path):
        if not path.is_file(): return self.send(404, dict(error="not found"))
        try: self.send(200, path.read_bytes())
        except OSError: self.send(503, dict(error="busy, try again"))

    def do_GET(self):
        p = self.path.split("?")[0].strip("/").split("/")
        try:
            if p == [""] or p == ["index.html"]: return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if p == ["api", "methods"]: return self.send(200, dict(methods=methods(), folder=str(TRAJ)))
            if p == ["api", "model"]: return self.send(200, model())
            if len(p) == 3 and p[:2] == ["api", "bench"] and NAME.match(p[2]): return self.file(TRAJ / p[2] / "bench.json")
            if len(p) == 4 and p[:2] == ["api", "plan"] and NAME.match(p[2]) and p[3].isdigit(): return self.file(TRAJ / p[2] / f"plan_{int(p[3])}.json")
            self.send(404, dict(error="not found"))
        except (BrokenPipeError, ConnectionError): pass
        except Exception as e:                            # noqa: BLE001  keep serving whatever one request does
            try: self.send(500, dict(error=f"{type(e).__name__}: {e}"))
            except OSError: pass

    def log_message(self, *a): pass


if __name__ == "__main__":
    if "--check-model" in sys.argv:
        m = model(); print(json.dumps({k: v for k, v in m.items() if k != "links"}, indent=1))
        for L in m["links"]: print(L["name"], L["joint"], [(q["kind"], q["tris"]) for q in L["parts"]])
        sys.exit()
    print(f"trajectory viewer on http://{HOST}:{PORT}/   (reading {TRAJ})", flush=True)
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()
