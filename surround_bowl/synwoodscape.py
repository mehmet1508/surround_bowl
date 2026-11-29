"""
synwoodscape.py
===============

Reading the SynWoodScape dataset (synthetic WoodScape, rendered in CARLA).

SynWoodScape provides, per sample, four fisheye images (FV, RV, MVL, MVR),
a bird's-eye-view (BEV) image from a pinhole camera 15 m above the vehicle,
and semantic labels for all five views. This module converts its calibration
into the project's camera objects and describes the BEV reference camera.

Calibration conventions (verified against the BEV reference images, see
REPORT.md section 8.2):

* intrinsics - WoodScape "radial_poly" model, r(theta) = k1 t + ... + k4 t^4,
  principal point (W - 1) / 2 + cx_offset, (H - 1) / 2 + cy_offset.
* rotation   - quaternion stored as [x, y, z, w], mapping the OpenCV camera
  frame to the ISO vehicle frame (x forward, y left, z up), EXCEPT that the
  roll angle carries the wrong sign (apparently not converted from CARLA's
  left-handed frame). Flipping the roll makes the lane markings of every
  camera agree with the BEV image.
* translation - "used in CARLA" metres, with an inconsistent layout: the
  front/rear entries are [x, y_carla, z] while the mirror entries are
  [x, z, y_carla]. y_carla points right, so y_iso = -y_carla.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from surround_bowl.camera_model import RadialPolyCamera
from surround_bowl.geometry import camera_rotation_from_mount, mount_angles_from_rotation

# SynWoodScape camera id -> project camera name.
CAMERA_NAMES = {"FV": "front", "RV": "rear", "MVL": "left", "MVR": "right"}

# Semantic class ids (CARLA palette used by SynWoodScape).
CLASS_ROAD_LINE = 6
CLASS_EGO_VEHICLE = 24

# Layout of the "translation used in CARLA" vector per camera (see docstring).
TRANSLATION_LAYOUT = {"FV": "x,y,z", "RV": "x,y,z", "MVL": "x,z,y", "MVR": "x,z,y"}

# Nominal WoodScape lens field of view.
FOV_DEG = 190.0


def corrected_rotation(quaternion_xyzw, fix_roll: bool = True) -> np.ndarray:
    """
    Camera-to-vehicle rotation, optionally with the roll sign fixed.

    The stored rotation is decomposed into the project's mounting angles
    (yaw about z, pitch down about y, roll about the optical axis, see
    geometry.py) and rebuilt with the roll negated.

    Inputs:  quaternion_xyzw - (4,) quaternion as stored in the JSON.
             fix_roll        - False returns the stored rotation unchanged
                               (used to quantify the effect of the fix).
    Outputs: (3, 3) rotation matrix R_cam_to_world.
    """
    # Rotation.from_quat expects scalar-last [x, y, z, w] order.
    stored = Rotation.from_quat(quaternion_xyzw).as_matrix()
    if not fix_roll:
        return stored
    # mount_angles_from_rotation(R) -> (yaw, pitch, roll) in degrees.
    yaw, pitch, roll = mount_angles_from_rotation(stored)
    # camera_rotation_from_mount(yaw, pitch, roll) -> R_cam_to_world.
    return camera_rotation_from_mount(yaw, pitch, -roll)


def vehicle_position(camera_id: str, translation) -> np.ndarray:
    """
    Convert a stored CARLA translation into the ISO vehicle frame.

    Inputs:  camera_id   - SynWoodScape camera id (FV, RV, MVL, MVR).
             translation - (3,) stored "translation used in CARLA".
    Outputs: (3,) camera position (x forward, y left, z up) in metres.
    """
    values = dict(zip(TRANSLATION_LAYOUT[camera_id].split(","), translation))
    return np.array([values["x"], -values["y"], values["z"]], dtype=np.float64)


def load_camera(path: Path, fix_roll: bool = True) -> RadialPolyCamera:
    """
    Read one SynWoodScape calibration JSON.

    Inputs:  path     - calibration_data/<ID>.json.
             fix_roll - apply the roll-sign correction (see module docstring).
    Outputs: RadialPolyCamera named with the project's camera names.
    """
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    camera_id = data["name"]
    intr, extr = data["intrinsic"], data["extrinsic"]
    if intr["model"] != "radial_poly":
        raise ValueError(f"{path}: unsupported intrinsic model {intr['model']}")
    width, height = int(intr["width"]), int(intr["height"])
    translation = next(v for k, v in extr.items() if k.startswith("translation"))
    return RadialPolyCamera(
        name=CAMERA_NAMES[camera_id],
        width=width,
        height=height,
        coeffs=[intr["k1"], intr["k2"], intr["k3"], intr["k4"]],
        cx=(width - 1) / 2.0 + intr["cx_offset"],
        cy=(height - 1) / 2.0 + intr["cy_offset"],
        aspect=intr["aspect_ratio"],
        fov_deg=FOV_DEG,
        rotation=corrected_rotation(extr["quaternion"], fix_roll),
        position=vehicle_position(camera_id, translation),
    )


def ego_mask_from_labels(label_images: list, margin_px: int = 4) -> np.ndarray:
    """
    Conservative ego-vehicle mask from semantic label images.

    The car body is rigid relative to the camera, so the union over several
    frames removes label noise; a small dilation adds a safety margin.

    Inputs:  label_images - list of (H, W) uint8 class-id images.
             margin_px    - dilation radius in pixels.
    Outputs: (H, W) uint8 mask, 255 = scene pixel, 0 = ego vehicle.
    """
    ego = np.zeros(label_images[0].shape, dtype=np.uint8)
    for labels in label_images:
        ego |= (labels == CLASS_EGO_VEHICLE).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin_px + 1, 2 * margin_px + 1))
    # cv2.dilate(mask, kernel) grows the ego region by margin_px pixels.
    return np.where(cv2.dilate(ego, kernel) > 0, 0, 255).astype(np.uint8)
