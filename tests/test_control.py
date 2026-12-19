import numpy as np

from pickplace.agent.control import JointTrajectory
from pickplace.agent.recovery import Action, GraspStatus, RecoveryPolicy, classify_grasp
from pickplace.simulation.interfaces import A_MAX, V_MAX


def test_trajectory_respects_limits_and_endpoints():
    rng = np.random.default_rng(1)
    points = np.cumsum(rng.uniform(-0.5, 0.5, (6, 7)), axis=0)
    traj = JointTrajectory(points)
    dt = 0.01
    samples = [traj.sample(t) for t in np.arange(0.0, traj.duration + dt, dt)]
    q, dq = (np.array(x) for x in zip(*samples))
    np.testing.assert_allclose(q[0], points[0], atol=1e-9)
    np.testing.assert_allclose(q[-1], points[-1], atol=1e-9)
    np.testing.assert_allclose(dq[[0, -1]], 0.0, atol=1e-6)
    assert np.all(np.abs(dq) <= V_MAX + 1e-9)
    # a corner may use one control period of A_MAX on top of the acceleration inside a segment
    assert np.all(np.abs(np.diff(dq, axis=0)) / dt <= 2 * A_MAX + 1e-6)


def test_trajectory_without_motion():
    traj = JointTrajectory([np.zeros(7), np.zeros(7)])
    assert traj.duration == 0.0


def test_grasp_classification():
    assert classify_grasp(0.040, 0.04) is GraspStatus.HELD
    assert classify_grasp(0.001, 0.04) is GraspStatus.EMPTY
    assert classify_grasp(0.060, 0.04) is GraspStatus.MISALIGNED


def test_recovery_gives_up_after_repeated_failures():
    policy = RecoveryPolicy(max_attempts=2)
    assert policy.next_action("red", GraspStatus.EMPTY) is Action.RESCAN_RETRY
    assert policy.next_action("red", GraspStatus.HELD) is Action.CONTINUE      # success resets the counter
    assert policy.next_action("red", GraspStatus.EMPTY) is Action.RESCAN_RETRY
    assert policy.next_action("red", GraspStatus.EMPTY) is Action.GIVE_UP
    assert policy.given_up == {"red"}
