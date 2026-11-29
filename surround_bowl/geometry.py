"""
geometry.py
===========

Coordinate-frame conventions and rotation helpers shared by the whole project.

Frames
------
* Vehicle / world frame (ISO 8855): x forward, y left, z up. The origin lies on
  the ground plane (z = 0) below the centre of the camera rig.
* Camera frame (OpenCV): x right, y down, z along the optical axis.

A camera pose is stored as ``R_cam_to_world`` (3x3) and ``position`` (3,), so
that ``p_world = R_cam_to_world @ p_cam + position``.

Mounting angles
---------------
``yaw``   rotation about world +z; 0 deg looks along +x (forward), +90 deg looks
          along +y (left).
``pitch`` downward tilt of the optical axis; positive values look at the ground.
``roll``  rotation about the (yawed, pitched) optical axis.
"""

import numpy as np

# Columns are the camera axes (x right, y down, z forward) expressed in the
# world frame for a camera with zero yaw/pitch/roll, i.e. looking along +x.
_CAMERA_BASE_ROTATION = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ]
)


def rotation_x(angle_rad: float) -> np.ndarray:
    """
    Build a right-handed rotation matrix about the x axis.

    Inputs:  angle_rad - rotation angle in radians.
    Outputs: (3, 3) rotation matrix.
    """
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_y(angle_rad: float) -> np.ndarray:
    """
    Build a right-handed rotation matrix about the y axis.

    Inputs:  angle_rad - rotation angle in radians.
    Outputs: (3, 3) rotation matrix.
    """
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotation_z(angle_rad: float) -> np.ndarray:
    """
    Build a right-handed rotation matrix about the z axis.

    Inputs:  angle_rad - rotation angle in radians.
    Outputs: (3, 3) rotation matrix.
    """
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def camera_rotation_from_mount(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """
    Convert intuitive mounting angles into a camera-to-world rotation.

    The camera is first aligned with the vehicle's forward axis, then rolled
    about its optical axis, pitched down (a positive rotation about world +y
    turns +x towards -z) and finally yawed about world +z.

    Inputs:  yaw_deg, pitch_deg, roll_deg - mounting angles in degrees.
    Outputs: (3, 3) rotation matrix R_cam_to_world.
    """
    yaw, pitch, roll = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    return rotation_z(yaw) @ rotation_y(pitch) @ rotation_x(roll) @ _CAMERA_BASE_ROTATION


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """
    Scale every row vector to unit length.

    Inputs:  vectors - (N, D) array.
    Outputs: (N, D) array of unit vectors (zero rows stay zero).
    """
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def mount_angles_from_rotation(rotation: np.ndarray) -> tuple:
    """
    Inverse of ``camera_rotation_from_mount``.

    Inputs:  rotation - (3, 3) camera-to-world rotation.
    Outputs: (yaw_deg, pitch_deg, roll_deg) such that
             camera_rotation_from_mount(yaw, pitch, roll) == rotation
             (pitch in [-90, 90]).
    """
    # Strip the fixed axis permutation, leaving Rz(yaw) @ Ry(pitch) @ Rx(roll).
    m = rotation @ _CAMERA_BASE_ROTATION.T
    yaw = np.arctan2(m[1, 0], m[0, 0])
    pitch = np.arcsin(np.clip(-m[2, 0], -1.0, 1.0))
    roll = np.arctan2(m[2, 1], m[2, 2])
    return tuple(float(a) for a in np.rad2deg([yaw, pitch, roll]))
