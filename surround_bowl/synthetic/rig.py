"""
rig.py
======

Definition of the synthetic surround-view rig: ego-vehicle body and four
190-degree fisheye cameras placed like a production car (grille, tailgate and
both side mirrors). Mounting positions and angles are loosely modelled on the
WoodScape rig so that overlap regions and ego-body visibility are realistic.
"""

import numpy as np

from surround_bowl.camera_model import KannalaBrandtCamera
from surround_bowl.geometry import camera_rotation_from_mount

# Ego-vehicle body (vehicle frame, metres): 4.6 m long, 1.9 m wide.
EGO_BOX_LO = np.array([-2.4, -0.95, 0.25])
EGO_BOX_HI = np.array([2.2, 0.95, 1.45])

# name: (position xyz [m], yaw [deg], pitch [deg], roll [deg])
CAMERA_MOUNTS = {
    "front": ((2.25, 0.0, 0.75), 0.0, 25.0, 0.0),
    "rear": ((-2.45, 0.0, 0.95), 180.0, 30.0, 0.0),
    "left": ((1.0, 1.0, 1.05), 90.0, 50.0, 0.0),
    "right": ((1.0, -1.0, 1.05), -90.0, 50.0, 0.0),
}

# Kannala-Brandt coefficients of the synthetic lens (monotonic up to 95 deg).
LENS_K = (0.03, -0.006, 0.0008, 0.0)
LENS_FOV_DEG = 190.0


def default_rig(width: int = 1280, height: int = 960) -> list:
    """
    Build the four calibrated synthetic cameras.

    Inputs:  width, height - image resolution in pixels. The focal length is
                             scaled with the width so the image circle keeps
                             the same relative size.
    Outputs: list of KannalaBrandtCamera (front, rear, left, right).
    """
    focal = 340.0 * width / 1280.0
    cameras = []
    for name, (position, yaw, pitch, roll) in CAMERA_MOUNTS.items():
        cameras.append(KannalaBrandtCamera(
            name=name,
            width=width,
            height=height,
            fx=focal,
            fy=focal,
            # Slightly decentred principal point, as in real lenses.
            cx=width / 2.0 + 0.6,
            cy=height / 2.0 - 1.8,
            k=LENS_K,
            fov_deg=LENS_FOV_DEG,
            # camera_rotation_from_mount(yaw, pitch, roll) -> R_cam_to_world.
            rotation=camera_rotation_from_mount(yaw, pitch, roll),
            position=position,
        ))
    return cameras
