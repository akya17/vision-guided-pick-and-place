"""Rigid transforms, forward kinematics of the Panda and the pinhole camera model.

Convention: T_a_b is the 4x4 pose of frame b expressed in frame a, so that p_a = T_a_b @ p_b.
"""
from __future__ import annotations

import numpy as np

D_FLANGE = 0.107          # flange offset along z7 [m]
HAND_YAW = -np.pi / 4     # hand frame is the flange rotated by -45 deg about z


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """4x4 homogeneous transform from a 3x3 rotation and a 3-vector."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform, using R^-1 = R^T."""
    # extract R and t
    R = T[:3, :3]
    t = T[:3, 3]

    T_inverted = np.eye(4)

    # transpose R
    R_T = R.T
    T_inverted[:3, :3] = R_T

    # -R^T * t
    T_inverted[:3, 3] = -R_T @ t

    return T_inverted


def rot_z(angle: float) -> np.ndarray:
    """3x3 rotation about z by `angle` [rad]."""
    cos = np.cos(angle)
    sin = np.sin(angle)

    M = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])

    return M


def dh_transform(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    """Transform of one link in modified Denavit-Hartenberg convention: Rx(alpha) Tx(a) Rz(theta) Tz(d)."""
    # rotate X by alpha
    cos = np.cos(alpha)
    sin = np.sin(alpha)

    Rx = make_T(np.array([[1, 0, 0],[0, cos, -sin],[0, sin, cos]]), np.zeros(3))

    # shift along x by a
    Tx = make_T(np.eye(3), np.array([a, 0, 0]))

    # rotate z axis by theta
    Rz = make_T(rot_z(theta), np.zeros(3))

    # shift along z by d

    Tz = make_T(np.eye(3), np.array([0, 0, d]))

    return Rx @ Tx @ Rz @ Tz


def fk_hand(q: np.ndarray) -> np.ndarray:
    """T_base_hand for the joint angles `q` (7,): seven DH links, the flange offset and the hand rotation."""
    # link parameters of assets/franka_emika_panda/panda.xml
    A     = [0,     0,         0,        0.0825,   -0.0825,  0,        0.088   ]
    D     = [0.333, 0,         0.316,    0,        0.384,    0,        0       ]
    ALPHA = [0,     -np.pi/2,  np.pi/2,  np.pi/2,  -np.pi/2, np.pi/2,  np.pi/2 ]
    #        joint.1  joint.2   joint.3   joint.4   joint.5   joint.6   joint.7

    # concatenate all 7 links
    T = np.eye(4)
    for i in range(7):
        T = T @ dh_transform(A[i], D[i], ALPHA[i], q[i])

    # flange + hand
    T_flange_hand = make_T(rot_z(HAND_YAW), np.array([0, 0, D_FLANGE]))
    T = T @ T_flange_hand

    return T

def camera_pose(q: np.ndarray, T_hand_cam: np.ndarray) -> np.ndarray:
    """T_base_cam of the wrist camera for the joint angles `q`."""
    return fk_hand(q) @ T_hand_cam


def transform_points(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Apply T to an (N, 3) array of points."""
    # extract R and t
    R = T[:3, :3]
    t = T[:3, 3]

    return P @ R.T + t


def backproject(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    """Pixel (u, v) with depth z along the optical axis -> 3D point in the camera frame."""
    # K = [[fx, 0, cx],
    #      [0, fy, cy],
    #      [0, 0, 1]]

    fx = K[0,0]
    fy = K[1,1]
    cx = K[0,2]
    cy = K[1,2]

    x = (u - cx) * z / fx

    y = (v - cy) * z / fy

    return np.array([x,y,z])


def backproject_depth(depth: np.ndarray, K: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Back-project all pixels with depth > 0 (inside `mask`, if given): points (N, 3) and pixels (N, 2)."""
    valid = depth > 0

    if mask is not None:
        valid = valid & mask

    # intrinsic
    fx = K[0,0]
    fy = K[1,1]
    cx = K[0,2]
    cy = K[1,2]

    v, u = np.nonzero(valid)

    z  = depth[v, u]

    x = (u - cx) * z / fx

    y = (v - cy) * z / fy

    points_cam = np.stack([x, y, z], axis=1)
    pixels_uv = np.stack([u, v], axis=1)

    return points_cam, pixels_uv


def project(p_cam: np.ndarray, K: np.ndarray) -> tuple[float, float]:
    """3D point in the camera frame -> pixel (u, v)."""
    x = p_cam[0]
    y = p_cam[1]
    z = p_cam[2]

    # intrinsic
    fx = K[0,0]
    fy = K[1,1]
    cx = K[0,2]
    cy = K[1,2]

    u = fx * x / z + cx
    v = fy * y / z + cy

    return(float(u), float(v))
