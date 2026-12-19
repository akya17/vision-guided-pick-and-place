import mujoco
import numpy as np

from pickplace.agent.planning import cartesian_path, solve_ik
from pickplace.agent.transforms import backproject, fk_hand, invert_T, project
from pickplace.simulation.config import Q_HOME
from pickplace.simulation.interfaces import Q_MAX, Q_MIN
from pickplace.simulation.scene import build_robot_only


def test_forward_kinematics_matches_mujoco():
    model = build_robot_only()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for q in rng.uniform(Q_MIN, Q_MAX, (50, 7)):
        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data)
        T = fk_hand(q)
        np.testing.assert_allclose(T[:3, 3], data.body("hand").xpos, atol=1e-6)
        np.testing.assert_allclose(T[:3, :3], data.body("hand").xmat.reshape(3, 3), atol=1e-6)


def test_inverse_transform():
    T = fk_hand(np.array(Q_HOME))
    np.testing.assert_allclose(invert_T(T) @ T, np.eye(4), atol=1e-12)


def test_projection_round_trip():
    K = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(project(backproject(40.0, 200.0, 0.6, K), K), (40.0, 200.0))


def test_ik_reaches_the_target():
    model = build_robot_only()
    target = fk_hand(np.array(Q_HOME) + [0.3, 0.2, -0.1, 0.2, 0.1, -0.2, 0.4])
    q = solve_ik(model, target, np.array(Q_HOME))
    assert q is not None
    np.testing.assert_allclose(fk_hand(q)[:3, 3], target[:3, 3], atol=1e-4)


def test_unreachable_pose_gives_none():
    target = fk_hand(np.array(Q_HOME))
    target[:3, 3] = [2.0, 0.0, 0.5]
    assert solve_ik(build_robot_only(), target, np.array(Q_HOME)) is None


def test_cartesian_path_is_straight():
    start = np.array(Q_HOME)
    T0, T1 = fk_hand(start), fk_hand(start)
    T1[:3, 3] += [0.05, 0.05, -0.15]
    path = cartesian_path(build_robot_only(), start, T1)
    assert path is not None
    d = (T1 - T0)[:3, 3] / np.linalg.norm((T1 - T0)[:3, 3])
    for q in path:
        r = fk_hand(q)[:3, 3] - T0[:3, 3]
        assert np.linalg.norm(r - (r @ d) * d) < 1e-3
