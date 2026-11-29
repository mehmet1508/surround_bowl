"""
test_synwoodscape.py
====================

Unit tests for the SynWoodScape calibration conversion (surround_bowl.synwoodscape),
the BEV camera (surround_bowl.bev) and the chamfer-based extrinsic refinement
(surround_bowl.extrinsic_refinement).
"""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from surround_bowl.bev import BevCamera
from surround_bowl.extrinsic_refinement import LaneObservation, bev_distance_map, chamfer_cost, refine_extrinsics
from surround_bowl.geometry import camera_rotation_from_mount, mount_angles_from_rotation
from surround_bowl.synwoodscape import corrected_rotation, ego_mask_from_labels, load_camera, vehicle_position


def test_roll_sign_is_corrected():
    """
    A quaternion encoding (yaw, pitch, -roll) is converted to (yaw, pitch, roll).

    Inputs:  none.
    Outputs: none (assertions).
    """
    stored = camera_rotation_from_mount(107.6, 76.2, -9.9)
    quat = Rotation.from_matrix(stored).as_quat()   # [x, y, z, w]
    angles = mount_angles_from_rotation(corrected_rotation(quat))
    np.testing.assert_allclose(angles, (107.6, 76.2, 9.9), atol=1e-6)
    np.testing.assert_allclose(corrected_rotation(quat, fix_roll=False), stored, atol=1e-12)


def test_translation_layouts():
    """
    Front/rear use [x, y_carla, z], mirrors [x, z, y_carla]; y_iso = -y_carla.

    Inputs:  none.
    Outputs: none (assertions).
    """
    np.testing.assert_allclose(vehicle_position("FV", [1.92, 0.0, 0.9]), [1.92, 0.0, 0.9])
    np.testing.assert_allclose(vehicle_position("MVL", [0.8, 1.0, -0.9]), [0.8, 0.9, 1.0])
    np.testing.assert_allclose(vehicle_position("MVR", [0.8, 1.0, 0.9]), [0.8, -0.9, 1.0])


def test_load_camera_from_json(tmp_path):
    """
    A WoodScape-style JSON becomes a RadialPolyCamera with the project name.

    Inputs:  tmp_path - pytest temporary directory.
    Outputs: none (assertions).
    """
    data = {"name": "MVL", "extrinsic": {
        "quaternion": Rotation.from_matrix(camera_rotation_from_mount(90.0, 60.0, 0.0)).as_quat().tolist(),
        "translation used in CARLA (CARLA reference)": [0.8, 1.0, -0.9]},
        "intrinsic": {"aspect_ratio": 1.0, "cx_offset": 2.0, "cy_offset": -1.0, "height": 966.0, "width": 1280.0,
                      "k1": 340.0, "k2": -26.0, "k3": 32.0, "k4": 0.5, "model": "radial_poly", "poly_order": 4}}
    path = tmp_path / "MVL.json"
    path.write_text(json.dumps(data))
    cam = load_camera(path)
    assert cam.name == "left" and (cam.width, cam.height) == (1280, 966)
    assert np.isclose(cam.cx, 639.5 + 2.0) and np.isclose(cam.cy, 482.5 - 1.0)
    np.testing.assert_allclose(cam.position, [0.8, 0.9, 1.0])
    np.testing.assert_allclose(cam.rotation[:, 2], camera_rotation_from_mount(90.0, 60.0, 0.0)[:, 2], atol=1e-9)


def test_ego_mask_union_and_margin():
    """
    The ego mask is the dilated union of class-24 pixels over all frames.

    Inputs:  none.
    Outputs: none (assertions).
    """
    a = np.zeros((40, 40), np.uint8)
    b = np.zeros((40, 40), np.uint8)
    a[30:, :10] = 24
    b[30:, 30:] = 24
    mask = ego_mask_from_labels([a, b], margin_px=2)
    assert mask[35, 5] == 0 and mask[35, 35] == 0       # both regions removed
    assert mask[28, 5] == 0 and mask[10, 20] == 255     # margin, untouched scene


def test_bev_camera_roundtrip():
    """
    ground_to_pixels inverts pixel_ground_grid; forward is up, left is left.

    Inputs:  none.
    Outputs: none (assertions).
    """
    bev = BevCamera()
    grid = bev.pixel_ground_grid()
    uv = bev.ground_to_pixels(grid.reshape(-1, 2)).reshape(bev.size, bev.size, 2)
    v, u = np.mgrid[0:bev.size, 0:bev.size]
    np.testing.assert_allclose(uv[..., 0], u, atol=1e-9)
    np.testing.assert_allclose(uv[..., 1], v, atol=1e-9)
    ahead_left = bev.ground_to_pixels(np.array([[5.0, 2.0]]))[0]
    assert ahead_left[1] < bev.size / 2 and ahead_left[0] < bev.size / 2


def test_refinement_recovers_perturbed_rotation():
    """
    Lane pixels generated with a known pose let the refinement undo a 3 deg
    yaw error.

    Inputs:  none.
    Outputs: none (assertions).
    """
    from surround_bowl.synthetic.rig import default_rig
    truth = default_rig(640, 480)[0]
    bev = BevCamera(size=512, fov_deg=90.0, height_m=15.0)

    # Synthetic BEV labels: three lane lines along x at y = -1.8, 0, 1.8 m.
    grid = bev.pixel_ground_grid()
    lines = np.any([np.abs(grid[..., 1] - y) < 0.08 for y in (-1.8, 0.0, 1.8)], axis=0)
    labels = np.where(lines & (grid[..., 0] > 2.5), 6, 7).astype(np.uint8)
    distance = bev_distance_map(labels, 6, 40.0)

    # Camera pixels seeing those lines (ground points projected with the true pose).
    xs = np.linspace(3.0, 12.0, 200)
    ground = np.concatenate([np.stack([xs, np.full_like(xs, y), np.zeros_like(xs)], 1) for y in (-1.8, 0.0, 1.8)])
    uv, _, ok = truth.project(ground)
    observation = LaneObservation(uv[ok], distance)

    perturbed = default_rig(640, 480)[0]
    perturbed.rotation = Rotation.from_euler("z", 3.0, degrees=True).as_matrix() @ truth.rotation
    assert chamfer_cost(perturbed, [observation], bev, 40.0) > 3 * chamfer_cost(truth, [observation], bev, 40.0)

    refined, before, after, _, _ = refine_extrinsics(perturbed, [observation], bev, restarts=1)
    yaw_error = abs(mount_angles_from_rotation(refined.rotation)[0] - mount_angles_from_rotation(truth.rotation)[0])
    assert after < before and yaw_error < 0.5
