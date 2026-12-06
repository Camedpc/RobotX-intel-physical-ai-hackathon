"""Start the lego_table MuJoCo simulation for Physical AI Studio.

    uv run run_sim.py                 # regenerate the scene, start the sim (Studio attaches to it)
    uv run run_sim.py --task rotate   # one brick on the inspection spot instead of all on the source plate
    uv run run_sim.py --seed 3        # repeatable brick layouts
    uv run run_sim.py -- --help       # everything after -- goes to `physicalai-mujoco start`
    uv run run_sim.py --install-studio ~/physical-ai-studio/application/backend/.venv
                                      # add the lego_table scenes to Studio's own "start simulation" scenes

Studio then sees a simulated SO-101 named "mujoco-so101-follow" with the cameras
overhead, overhead_depth, side, side_depth and wrist; teleoperate it with the real leader arm and record as usual.
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def install_pth(python: str = sys.executable) -> None:
    """Make every Python process of *python*'s venv register the scene (see lego_scene.py)."""
    purelib = subprocess.check_output(
        [python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], text=True
    ).strip()
    pth = Path(purelib) / "lego_scene.pth"
    content = f"import sys; sys.path.insert(0, {str(HERE)!r}); import lego_scene\n"
    if not pth.exists() or pth.read_text() != content:
        pth.write_text(content)
        print(f"Installed {pth}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["pick", "rotate"], default="pick", help="Start state of every reset")
    parser.add_argument("--seed", type=int, help="Fixed seed: every reset gives the same layout")
    parser.add_argument("--install-studio", type=Path, metavar="VENV", help="Studio backend venv to register the scene in, then exit")
    parser.add_argument("extra", nargs="*", help="Extra arguments for physicalai-mujoco start (after --)")
    args = parser.parse_args()

    subprocess.run([sys.executable, str(HERE / "make_scene.py")], check=True)
    if args.install_studio:
        install_pth(str(args.install_studio.expanduser() / "bin" / "python"))
        print("Restart Studio; lego_table and lego_table_rotate are then scenes of the MuJoCo SO-101 robot.")
        return
    install_pth()

    cmd = [sys.executable, "-m", "physicalai_mujoco_plugin", "start", "--profile", "so101", "--scene", "lego_table" if args.task == "pick" else "lego_table_rotate"]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    cmd += args.extra
    print("Running:", " ".join(cmd))
    # A fresh interpreter so the .pth registration also applies to this process.
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
