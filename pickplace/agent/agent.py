"""Pick-and-place agent: find the bin, scan the table, then move the cubes one at a time.

The agent only uses what a real robot would know: camera images, joint encoders and the configured map
(bin dimensions and obstacles). It never reads cube poses from the simulator.
"""
from __future__ import annotations

import numpy as np

from pickplace.simulation.interfaces import RobotInterface

from .control import JointTrajectory, execute_trajectory, settle
from .grasp import close_gripper, open_gripper, plan_grasp, plan_place
from .localization import estimate_bin_pose, estimate_cube_pose
from .perception import detect_cubes
from .planning import cartesian_path, plan_path, plan_task, solve_ik
from .recovery import Action, GraspStatus, RecoveryPolicy, classify_grasp, still_holding
from .transforms import camera_pose

_R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])   # top-down hand orientation (see grasp.py)


def _top_down_hand_pose(p_tcp, yaw: float = 0.0) -> np.ndarray:
    """Hand pose whose TCP is at `p_tcp`, pointing straight down with the given yaw."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ _R_DOWN
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(p_tcp, float) - R[:, 2] * 0.1034
    return T


SCAN_TCP = np.array([0.47, 0.09, 0.55])   # TCP position of the observation pose (base frame)
RELEASE_WIDTH = 0.06
# Where to look for a hidden bin: the camera looks ~9 cm towards -y of the hand, so a hand at y = +/-y_mid + 0.09
# centres the view on a bin at y = +-y_mid. With these poses a bin anywhere in the default prior
# (x 0.28-0.52, |y| 0.32-0.50, any yaw) is completely inside the image.
BIN_SCAN_X, BIN_SCAN_Z, CAM_Y_OFFSET = 0.43, 0.55, 0.09


class PickPlaceAgent:
    def __init__(self, robot: RobotInterface, seed: int = 0):
        self.robot = robot
        self.task = robot.task
        self.model = robot.load_robot_model()
        self.checker = robot.collision_checker()
        self.rng = np.random.default_rng(seed)
        self.policy = RecoveryPolicy(max_attempts=3)
        self.placed_bin_xy: list[np.ndarray] = []
        top = max([o.half[2] * 2 for o in self.task.obstacles] + [self.task.bin.wall_height, 0.0])
        self.transit_z = max(0.35, top + 0.20)
        self.log: list[str] = []

    # Motion helpers
    def _q(self) -> np.ndarray:
        return self.robot.get_joint_state()[0]

    def _play(self, waypoints, monitor=None) -> bool:
        traj = JointTrajectory(waypoints)
        ok = execute_trajectory(self.robot, traj, monitor)
        if ok:
            settle(self.robot, np.asarray(waypoints[-1]), tol=0.004, timeout=1.5)
        return ok

    def ik_candidates(self, T_hand) -> list:
        """Distinct IK solutions for a hand pose, best posture first.

        The Panda is redundant (7 joints for a 6D pose): an IK started from the current posture
        keeps its drifted elbow angle and can end up in a branch from which straight Cartesian moves
        are impossible. We therefore rank solutions by distance to the nominal ready posture (joints
        2-6; joint 1 follows the target azimuth, joint 7 the grasp yaw).
        """
        q0 = self._q()
        az = float(np.arctan2(T_hand[1, 3], T_hand[0, 3]))
        seeds = [np.r_[az, self.robot.q_home[1:]], self.robot.q_home, np.r_[az, q0[1:]], q0]
        sols: list[np.ndarray] = []
        for seed in seeds:
            q = solve_ik(self.model, T_hand, seed)
            if q is not None and not any(np.allclose(q, o, atol=1e-3) for o in sols):
                sols.append(q)
        sols.sort(key=lambda q: float(np.linalg.norm((q - self.robot.q_home)[1:6])))
        return sols

    def goto_pose(self, T_hand, gripper_width: float = 0.08, monitor=None, require=None) -> bool:
        """
        Free-space move (collision-checked joint-space path) to a hand pose, using the best IK branch.
        `require(q)` may veto a candidate, e.g. when the following straight-line move is impossible
        from it.
        """
        q0 = self._q()
        for q_goal in self.ik_candidates(T_hand):
            if require is not None and not require(q_goal):
                continue
            path = plan_path(q0, q_goal, self.checker, self.rng, gripper_width=gripper_width)
            if path is not None:
                return self._play(path, monitor)
        self.log.append("goto_pose: no IK/path")
        return False

    def line_to(self, T_hand, monitor=None) -> bool:
        """Straight Cartesian move."""
        path = cartesian_path(self.model, self._q(), T_hand)
        if path is None:
            self.log.append("line_to: IK failed")
            return False
        return self._play(path, monitor)

    def scan(self):
        """Look at the workspace and return the estimated poses of all requested cubes that are visible."""
        T_scan = _top_down_hand_pose(SCAN_TCP, 0.0)
        self.goto_pose(T_scan)
        for _ in range(10):  # let the arm stop shaking before taking the picture
            self.robot.step()
        obs = self.robot.get_observation()
        T_base_cam = camera_pose(obs.q, self.robot.T_hand_cam)
        colors = [c for c in self.task.pick_colors if c not in self.policy.given_up]
        ests = []
        for det in detect_cubes(obs.rgb, colors):
            est = estimate_cube_pose(det, obs.depth, self.robot.K, T_base_cam, self.task.cube_size)
            if est is not None:
                ests.append(est)
        return ests

    def bin_scan_poses(self):
        """Two hand poses from which a bin anywhere in the prior region is completely visible."""
        ym = 0.5 * (self.task.bin.search_y_abs[0] + self.task.bin.search_y_abs[1])
        return [_top_down_hand_pose([BIN_SCAN_X, ym + CAM_Y_OFFSET, BIN_SCAN_Z], 0.0),     # bin on the +y side
                _top_down_hand_pose([BIN_SCAN_X, -ym + CAM_Y_OFFSET, BIN_SCAN_Z], 0.0)]    # bin on the -y side

    def locate_bin(self) -> bool:
        """Find a hidden bin and add its pose to the task and the collision checker.

        Looks at both sides of the robot in turn. Returns True if the pose is known afterwards.
        """
        if self.task.bin.pose_known:
            self.log.append("locate_bin: pose already known")
            return True

        for T_obs in self.bin_scan_poses():
            if not self.goto_pose(T_obs):
                continue

            self.robot.step(10) # let arm stop shaking
            obs = self.robot.get_observation()

            T_base_cam = camera_pose(obs.q, self.robot.T_hand_cam)
            est = estimate_bin_pose(obs.rgb, obs.depth, self.robot.K, T_base_cam, self.task.bin,
                                    self.task.obstacles)

            if est is not None:
                self.task = self.task.with_bin_pose(est.position, est.yaw)
                self.checker = self.robot.collision_checker(task=self.task) # now with bin walls

                self.log.append(f"locate_bin: bin at {np.round(est.position, 3)}, yaw {np.degrees(est.yaw):.1f} deg")
                return True

        self.log.append("locate_bin: bin not found")
        return False

    def pick_and_place(self, goal) -> bool:
        """Pick up one cube and place it in the bin.

        The gripper width is monitored during lift, transport and lowering, so a dropped cube stops the motion
        immediately. The bin cell is only marked as used after the release. Returns True on success; a failure is
        reported to the recovery policy, which decides between a retry and giving up on this colour.
        """
        robot, task = self.robot, self.task

        cube_size = task.cube_size
        color = goal.cube.color
        grasp = plan_grasp(goal.cube, cube_size)

        def holding() -> bool:  # transport
            return still_holding(robot.get_joint_state()[2], cube_size)

        def fail(reason: str, status: GraspStatus = GraspStatus.MISALIGNED) -> bool:
            # open, back off upwards, count failure for this color
            open_gripper(robot, 0.08, duration=3)

            self.line_to(grasp.T_pregrasp) or self.goto_pose(grasp.T_pregrasp)
            action = self.policy.next_action(color, status)

            self.log.append(f"pick_and_place {color}: {reason} -> {action.name}")
            return False

        # above the cube
        open_gripper(robot, 0.08, duration=0.2)

        if not self.goto_pose(grasp.T_pregrasp, require=lambda q: cartesian_path(self.model, q, grasp.T_grasp) is not None):
            return fail("pre-grasp unreachable")

        if not self.line_to(grasp.T_grasp):
            return fail("descent failed")

        # grasp and check
        width = close_gripper(robot)
        status = classify_grasp(width, cube_size)

        if self.policy.next_action(color, status) != Action.CONTINUE:
            open_gripper(robot, 0.08, duration=0.3)
            self.line_to(grasp.T_pregrasp)

            self.log.append(f"pick_and_place {color}: grasp {status.name} (gap {width * 1000:.1f} mm)")

            return False

        # lift and carry, aborting as soon as the cube slips out

        T_above, T_release = plan_place(goal.place_xy, goal.place_yaw, task.bin_floor_top, cube_size, transit_z=self.transit_z)

        if not self.line_to(grasp.T_lift, monitor=holding):
            return fail("cube lost while lifting", GraspStatus.EMPTY)

        if not self.goto_pose(T_above, gripper_width=cube_size, monitor=holding, require=lambda q: cartesian_path(self.model, q, T_release) is not None):
            return fail("transport failed or cube lost", GraspStatus.EMPTY if not holding() else GraspStatus.MISALIGNED)

        if not self.line_to(T_release, monitor=holding):
            return fail("cube lost while lowering", GraspStatus.EMPTY)

        # release, remember the cell only now, back off upwards

        open_gripper(robot, RELEASE_WIDTH)

        self.placed_bin_xy.append(np.asarray(goal.place_xy, float))
        self.line_to(T_above)

        self.log.append(f"pick_and_place {color}: placed at {np.round(goal.place_xy, 3)}")
        return True

    def run(self) -> None:
        """Locate the bin, then repeat scan -> plan -> pick and place until no requested cube is left."""
        if not self.locate_bin():
            return
        max_rounds = 4 * len(self.task.pick_colors) + 4
        for _ in range(max_rounds):
            goals = plan_task(self.scan(), self.task, self.placed_bin_xy)
            goals = [g for g in goals if g.cube.color not in self.policy.given_up]
            if not goals:
                break
            self.pick_and_place(goals[0])
        # Park at the observation pose with an open gripper
        open_gripper(self.robot, 0.08, duration=0.2)
        self.goto_pose(_top_down_hand_pose(SCAN_TCP, 0.0))
