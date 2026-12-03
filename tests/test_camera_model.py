"""
test_camera_model.py
====================

Unit tests for the fisheye camera model and frame conventions
(surround_bowl.camera_model, surround_bowl.geometry).
"""

import cv2
import numpy as np
import pytest

from surround_bowl.camera_model import FisheyeCamera, RadialPolyCamera, camera_from_dict
from surround_bowl.geometry import camera_rotation_from_mount, mount_angles_from_rotation


@pytest.fixture
def camera(mini_rig) -> FisheyeCamera:
    """
    The front camera of the fixture rig (Kannala-Brandt, 190 deg).

    Inputs:  mini_rig - SurroundDataset fixture (conftest.py).
    Outputs: KannalaBrandtCamera.
    """
    return mini_rig.cameras[0]


def test_mount_rotation_axes():
    """
    A camera with yaw 90 deg and no pitch must look along +y (vehicle left),
    with image 'down' pointing to world -z.

    Inputs:  none.
    Outputs: none (assertions).
    """
    rot = camera_rotation_from_mount(90.0, 0.0, 0.0)
    np.testing.assert_allclose(rot[:, 2], [0, 1, 0], atol=1e-12)   # optical axis
    np.testing.assert_allclose(rot[:, 1], [0, 0, -1], atol=1e-12)  # image down
    # Positive pitch tilts the optical axis towards the ground.
    assert camera_rotation_from_mount(0.0, 30.0)[2, 2] < 0


def test_project_unproject_roundtrip_wide_angle(camera):
    """
    Pixels -> rays -> pixels must be the identity, including rays beyond
    90 deg from the optical axis (190 deg lens).

    Inputs:  camera - fixture.
    Outputs: none (assertions).
    """
    rng = np.random.default_rng(0)
    uv = rng.uniform([0, 0], [camera.width - 1, camera.height - 1], size=(2000, 2))
    inside = camera.pixel_theta(uv) <= camera.theta_max
    rays = camera.unproject(uv[inside])
    points = camera.position + 7.5 * rays
    uv2, theta, valid = camera.project(points)
    assert np.all(valid)
    assert theta.max() > np.pi / 2  # really exercised the > 90 deg region
    np.testing.assert_allclose(uv2, uv[inside], atol=1e-6)


def test_matches_opencv_fisheye_in_front_hemisphere(camera):
    """
    For theta < 90 deg the model must agree with cv2.fisheye.projectPoints.

    Inputs:  camera - fixture.
    Outputs: none (assertions).
    """
    rng = np.random.default_rng(1)
    pc = rng.normal(size=(500, 3))
    pc[:, 2] = np.abs(pc[:, 2]) + 0.3          # strictly in front of the camera
    world = pc @ camera.rotation.T + camera.position
    uv, _, _ = camera.project(world)

    k_mat = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]])
    # cv2.fisheye.projectPoints(obj (N,1,3), rvec, tvec, K, D) -> (N,1,2) pixels.
    ref, _ = cv2.fisheye.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k_mat, camera.k)
    np.testing.assert_allclose(uv, ref.reshape(-1, 2), atol=1e-6)


def test_points_behind_fov_are_invalid(camera):
    """
    A point directly behind the camera lies outside the 190 deg FOV.

    Inputs:  camera - fixture.
    Outputs: none (assertions).
    """
    behind = camera.position - 3.0 * camera.rotation[:, 2]
    _, theta, valid = camera.project(behind[None, :])
    assert not valid[0] and theta[0] > camera.theta_max


def test_serialisation_roundtrip(camera):
    """
    to_dict / camera_from_dict must preserve every parameter.

    Inputs:  camera - fixture.
    Outputs: none (assertions).
    """
    copy = camera_from_dict(camera.to_dict())
    np.testing.assert_allclose(copy.rotation, camera.rotation)
    np.testing.assert_allclose(copy.position, camera.position)
    np.testing.assert_allclose(copy.k, camera.k)
    assert (copy.fx, copy.cx, copy.cy, copy.fov_deg) == (camera.fx, camera.cx, camera.cy, camera.fov_deg)


def woodscape_camera() -> RadialPolyCamera:
    """
    Camera with the SynWoodScape front-camera intrinsics (radial_poly model).

    Inputs:  none.
    Outputs: RadialPolyCamera.
    """
    return RadialPolyCamera(name="FV", width=1280, height=966,
                            coeffs=(341.725, -26.4448, 32.7864, 0.50499),
                            cx=639.5 + 0.329055, cy=482.5 - 3.5506, aspect=1.00021,
                            fov_deg=190.0, rotation=camera_rotation_from_mount(0.0, 30.0),
                            position=(1.92, 0.0, 0.9))


def test_radial_poly_roundtrip_and_serialisation():
    """
    The WoodScape model must invert exactly over the whole FOV and survive
    to_dict / camera_from_dict.

    Inputs:  none.
    Outputs: none (assertions).
    """
    cam = woodscape_camera()
    theta = np.linspace(0.0, cam.theta_max, 500)
    np.testing.assert_allclose(cam.theta_from_radius(cam.radius_from_theta(theta)), theta, atol=1e-9)

    rng = np.random.default_rng(2)
    uv = rng.uniform([0, 0], [cam.width - 1, cam.height - 1], size=(2000, 2))
    uv = uv[cam.pixel_theta(uv) <= cam.theta_max]
    uv2, _, valid = cam.project(cam.position + 4.0 * cam.unproject(uv))
    assert np.all(valid)
    np.testing.assert_allclose(uv2, uv, atol=1e-6)

    copy = camera_from_dict(cam.to_dict())
    assert isinstance(copy, RadialPolyCamera)
    np.testing.assert_allclose(copy.coeffs, cam.coeffs)
    assert (copy.aspect, copy.cx, copy.cy) == (cam.aspect, cam.cx, cam.cy)


def test_mount_angles_roundtrip():
    """
    mount_angles_from_rotation inverts camera_rotation_from_mount.

    Inputs:  none.
    Outputs: none (assertions).
    """
    for angles in [(0.0, 30.0, 0.0), (107.6, 76.2, 9.9), (-111.6, 75.8, -8.5), (179.0, 49.0, 0.2)]:
        recovered = mount_angles_from_rotation(camera_rotation_from_mount(*angles))
        np.testing.assert_allclose(recovered, angles, atol=1e-9)
