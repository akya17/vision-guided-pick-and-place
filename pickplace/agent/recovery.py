"""Grasp verification and the retry policy."""
from __future__ import annotations

from enum import Enum


class GraspStatus(Enum):
    HELD = "held"               # fingers stopped on something cube-sized
    EMPTY = "empty"             # fingers (almost) closed: nothing between them
    MISALIGNED = "misaligned"   # something else (cube grabbed on a corner / wrong width)


class Action(Enum):
    CONTINUE = "continue"
    RESCAN_RETRY = "rescan_retry"   # open gripper, go back up, scan again, plan again
    GIVE_UP = "give_up"             # skip this colour


def classify_grasp(width: float, cube_size: float, tol: float = 0.012) -> GraspStatus:
    """Judge a grasp by the final finger gap: cube-sized (HELD), closed (EMPTY) or anything else (MISALIGNED)."""
    if abs(width - cube_size) <= tol: # gap about one cube edge, gripper sits on two faces
        return GraspStatus.HELD

    if width < tol: # fully closed, nothing between the grippers
        return GraspStatus.EMPTY

    return GraspStatus.MISALIGNED # anything else.


def still_holding(width: float, cube_size: float, tol: float = 0.015) -> bool:
    """True while the finger gap still matches the cube; used to notice a drop during transport."""
    return abs(width - cube_size) <= tol


class RecoveryPolicy:
    """Bounded retries per colour.

    A successful grasp resets the colour's failure counter. Each failure asks for a new scan and another attempt,
    until `max_attempts` failures in a row put the colour in `given_up`.
    """
    def __init__(self, max_attempts: int = 3):
        self.max_attempts = max_attempts
        self.failures: dict[str, int] = {}
        self.given_up: set[str] = set()

    def next_action(self, color: str, status: GraspStatus) -> Action:

        if status == GraspStatus.HELD:
            self.failures[color] = 0
            return Action.CONTINUE
        self.failures[color] = self.failures.get(color, 0) + 1

        if self.failures[color] < self.max_attempts:
            return Action.RESCAN_RETRY

        self.given_up.add(color)
        return Action.GIVE_UP
