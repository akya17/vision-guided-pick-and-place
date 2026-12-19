"""Record an episode as an animated GIF, with the wrist camera as an inset (needs pillow).

    python scripts/record_demo.py scenes/obstacles.yaml --out docs/demo.gif
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from run_episode import select_gl_backend  # noqa: E402

select_gl_backend(viewer=False)            # before anything imports mujoco

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from pickplace.agent.agent import PickPlaceAgent  # noqa: E402
from pickplace.simulation.config import load_config  # noqa: E402
from pickplace.simulation.env import PickPlaceEnv  # noqa: E402
from pickplace.simulation.evaluator import Evaluator  # noqa: E402
from pickplace.simulation.scene import CAM_NAME  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--out", type=Path, default=Path("demo.gif"))
    ap.add_argument("--speed", type=float, default=5.0, help="playback speed relative to simulated time")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--size", type=int, nargs=2, default=(560, 380), metavar=("W", "H"))
    ap.add_argument("--azimuth", type=float, default=150.0)
    ap.add_argument("--elevation", type=float, default=-32.0)
    ap.add_argument("--distance", type=float, default=1.75)
    a = ap.parse_args()

    env = PickPlaceEnv(load_config(a.scene))
    evaluator = Evaluator(env)
    w, h = a.size
    main_view = mujoco.Renderer(env.model, h, w)
    inset = mujoco.Renderer(env.model, h // 3, h // 3 * 4 // 3)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.32, 0.08, 0.22)
    cam.distance, cam.azimuth, cam.elevation = a.distance, a.azimuth, a.elevation
    frames: list[np.ndarray] = []
    period = a.speed / a.fps               # simulated seconds between two frames

    def capture(e: PickPlaceEnv) -> None:
        if e.time < len(frames) * period:
            return
        main_view.update_scene(e.data, cam)
        img = main_view.render().copy()
        inset.update_scene(e.data, CAM_NAME)
        small = inset.render()
        sh, sw = small.shape[:2]
        img[6:sh + 10, w - sw - 10:w - 6] = 255
        img[8:sh + 8, w - sw - 8:w - 8] = small
        frames.append(img)

    env.add_step_callback(capture)
    PickPlaceAgent(env.robot_interface()).run()
    print(evaluator.finalize().summary())
    main_view.close()
    inset.close()
    env.close()

    # one shared palette keeps the colours stable from frame to frame
    sample = Image.fromarray(np.concatenate(frames[::max(1, len(frames) // 8)]))
    palette = sample.quantize(128)
    images = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(a.out, save_all=True, append_images=images[1:], duration=round(1000 / a.fps), loop=0, optimize=True)
    print(f"{a.out}: {len(frames)} frames, {a.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
