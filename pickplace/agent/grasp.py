"""Grasp and place poses, and gripper actions.

All grasps are top-down. The hand is turned by the cube's yaw so that the fingers close on two opposite faces.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .localization import CubeEstimate
from .transforms import invert_T, make_T, rot_z

R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
TCP_OFFSET = 0.1034  # hand -> TCP along hand z


@dataclass
class GraspPlan:
    T_pregrasp: np.ndarray  # hand poses (base frame)
    T_grasp: np.ndarray
    T_lift: np.ndarray


def hand_pose_for_tcp(p_tcp: np.ndarray, yaw: float) -> np.ndarray:
    """Top-down hand pose (base frame) that puts the TCP at `p_tcp` with the given yaw."""
    R = rot_z(yaw) @ R_DOWN # top down orientation, turned about base z
    p_hand = np.asarray(p_tcp, float) - R[:, 2] * TCP_OFFSET # hand sits behind TCP with TCP_OFFSET
    # R[:, 2] hand-z-axis, direction of the gripper
    return make_T(R, p_hand)


def plan_grasp(cube: CubeEstimate, cube_size: float, approach_height: float = 0.12, lift_z: float = 0.40) -> GraspPlan:
    """Pre-grasp, grasp and lift poses for a cube, all aligned with its yaw."""
    center = np.asarray(cube.position, float)

    yaw = cube.yaw

    T_grasp = hand_pose_for_tcp(center, yaw)

    T_pregrasp = hand_pose_for_tcp(center + np.array([0.0, 0.0, approach_height]), yaw)

    T_lift = hand_pose_for_tcp(np.array([center[0], center[1], lift_z]), yaw)

    return GraspPlan(T_pregrasp=T_pregrasp, T_grasp=T_grasp, T_lift=T_lift)


def plan_place(place_xy: np.ndarray, place_yaw: float, floor_top: float, cube_size: float, drop_clearance: float = 0.025,
               transit_z: float = 0.40) -> tuple[np.ndarray, np.ndarray]:
    """Pose above the bin cell, and the release pose with the cube `drop_clearance` above the bin floor."""
    x, y = float(place_xy[0]), float(place_xy[1])
    z_release = floor_top + drop_clearance + cube_size / 2 # held by its center

    T_above = hand_pose_for_tcp(np.array([x, y, transit_z]), place_yaw)
    T_release = hand_pose_for_tcp(np.array([x, y, z_release]), place_yaw)

    return T_above, T_release


def close_gripper(robot, timeout: float = 1.5) -> float:
    """Close until the fingers stop moving (or `timeout`); returns the final finger gap [m]."""
    robot.set_gripper_width(0.0)

    t_end = robot.time + timeout

    last = robot.get_joint_state()[2]

    still = 0

    robot.step(5) # start to move the gripper

    while robot.time < t_end:
        robot.step()
        w = robot.get_joint_state()[2]
        still = still + 1 if abs(w - last) < 2e-5 else 0 # less than 0.02 mm per step
        last = w
        if still >= 10: # stop if waited for 10 ms
            break

    return float(robot.get_joint_state()[2])


def open_gripper(robot, width: float = 0.08, duration: float = 0.4) -> None:
    """Command the finger gap `width` and wait for `duration` simulated seconds."""
    robot.set_gripper_width(width)

    robot.step(max(1, int(round(duration / robot.control_dt))))
