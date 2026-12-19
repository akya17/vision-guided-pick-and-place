# Vision-Guided Pick and Place

A simulated Franka Emika Panda clears coloured cubes from a table into a bin, using **only its wrist-mounted RGB-D
camera and joint encoders**. It finds the bin, locates every cube, plans collision-free motions around obstacles, and
notices and repairs failed grasps. No cube position is ever read from the simulator.

![The robot finds the bin and moves four cubes into it; the inset shows the wrist camera](docs/demo.gif)

*5x speed. The inset is what the robot sees. The dark blocks are obstacles.*

## Results

300 random scenes with 1-6 cubes, 0-2 obstacles and a bin at an unknown position and rotation:

| | |
|---|---|
| Cubes placed in the bin | **1049 / 1050 (99.9 %)** |
| Scenes completed | 299 / 300 |
| Scenes with a collision | 0 / 300 |
| Time per cube | 12.5 s (simulated) |

Reproduce it with `python scripts/benchmark.py --scenes 300 --first-seed 5000`. These scenes were not used during
development.

## How it works

```
 wrist camera ──► find the bin ──► scan the table ──► choose cube and free bin cell
                                        ▲                          │
                                        │                          ▼
                              retry with a new scan ◄── grasp ── plan motion ──► carry ──► release
                                                      failed?                  dropped?
```

| Step | Method | Code |
|---|---|---|
| Detect cubes | HSV colour segmentation and connected components | [`perception.py`](pickplace/agent/perception.py) |
| Locate cubes | Back-projected depth points; position from the top face, rotation from the edges of its convex hull | [`localization.py`](pickplace/agent/localization.py) |
| Locate the bin | The smallest rectangle around all points at wall height. Geometry is used because a tan bin on a grey table has no reliable colour | [`localization.py`](pickplace/agent/localization.py) |
| Kinematics | Forward kinematics from the Panda's DH parameters, damped-least-squares inverse kinematics | [`transforms.py`](pickplace/agent/transforms.py), [`planning.py`](pickplace/agent/planning.py) |
| Plan motion | RRT-Connect with path shortcutting for free motion, straight Cartesian lines for approach and lift | [`planning.py`](pickplace/agent/planning.py) |
| Follow the path | Time-scaled joint trajectories within the velocity and acceleration limits | [`control.py`](pickplace/agent/control.py) |
| Check the grasp | The finger gap shows whether the cube is held, missed or badly gripped. It is monitored while carrying, so a dropped cube is noticed at once | [`grasp.py`](pickplace/agent/grasp.py), [`recovery.py`](pickplace/agent/recovery.py) |
| Recover | Open, retreat, scan again and retry, with at most three attempts per cube | [`recovery.py`](pickplace/agent/recovery.py) |

[`agent.py`](pickplace/agent/agent.py) connects these steps.

## Getting started

You need Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python scripts/run_episode.py scenes/obstacles.yaml             # run one scene and print the result
python scripts/run_episode.py scenes/obstacles.yaml --viewer    # watch it live
```

On macOS, the live viewer needs `mjpython` in place of `python`. It is installed together with MuJoCo.

More things to try:

```bash
python scripts/run_episode.py --random-seed 12 --cubes 5 --obstacles 2 --randomize-bin --hide-bin
python scripts/record_demo.py scenes/obstacles.yaml --out demo.gif
python scripts/benchmark.py --scenes 100 --workers 4
python -m pytest
```

Keep the pinned package versions. NumPy 2.2.6 on Python 3.14 silently corrupts some large array subtractions, which
breaks the colour detection. A test checks for this.

## Scenes

| Scene | What it shows |
|---|---|
| `single_cube` | The smallest scene, with a known bin position |
| `three_cubes` | The basic task, with a hidden bin as in most scenes |
| `four_colors_rotated_bin` | A rotated bin |
| `obstacles` | Planning around obstacles |
| `distractors` | Only the requested colours may be moved |
| `slots` | Every colour has its own place in the bin (known bin position) |
| `fault_drop` | The gripper is forced open while lifting |
| `fault_nudge` | A cube is pushed after the first camera image |

## Project structure

```
pickplace/agent/        perception, localisation, planning, control and recovery
pickplace/simulation/   MuJoCo scene, robot interface, collision checker and evaluator
scenes/                 scene descriptions (YAML)
scripts/                run a scene, benchmark, record a demo
tests/                  kinematics, trajectories and complete episodes
assets/                 Franka Emika Panda model
```

## Limitations

- The robot works in simulation only and has not been tested on real hardware.
- Cubes have a known size and distinct, saturated colours. The positions of the obstacles are given.
- Cubes in the bin are only partly visible from the scan pose, so their estimated position can be about 2 cm off. With
  six cubes this can make a free cell look occupied, which caused the one missed cube in the benchmark.

## Credits

This started as a team project in a robotics course at the University of Stuttgart, where I worked on all parts of the
agent together with my teammates. The course provided the original simulation framework (`pickplace/simulation`), the
scenes and the interfaces. For this version I restructured the project and added the benchmark, the tests and the demo
recorder.

The robot model in `assets/franka_emika_panda` comes from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and is licensed under
[Apache 2.0](assets/franka_emika_panda/LICENSE).
