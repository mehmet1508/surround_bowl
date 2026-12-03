"""
test_bev.py
===========

Unit tests for the bird's-eye-view utilities (surround_bowl.bev).
"""

import numpy as np

from surround_bowl.bev import BevCamera, render_floor_view
from surround_bowl.bowl import BowlSurface
from surround_bowl.config import BowlParams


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


def test_render_floor_view_reads_the_right_texels():
    """
    A texture whose colour encodes the azimuth sector must appear in the
    matching direction of the top-down rendering, and only on the floor.

    Inputs:  none.
    Outputs: none (assertions).
    """
    bowl = BowlSurface(BowlParams(flat_radius=5.0, aspect_y=1.0))
    texture = np.zeros((64, 256, 3), np.uint8)
    texture[:, :64] = (255, 0, 0)       # u in [0, 0.25): azimuth 0-90 deg (front-left)
    texture[:, 128:192] = (0, 0, 255)   # u in [0.5, 0.75): azimuth 180-270 deg (rear-right)
    bev = BevCamera(size=200, fov_deg=90.0, height_m=10.0)

    image, on_floor = render_floor_view(texture, bowl, bev)
    front_left = bev.ground_to_pixels(np.array([[2.0, 2.0]]))[0].astype(int)
    rear_right = bev.ground_to_pixels(np.array([[-2.0, -2.0]]))[0].astype(int)
    assert tuple(image[front_left[1], front_left[0]]) == (255, 0, 0)
    assert tuple(image[rear_right[1], rear_right[0]]) == (0, 0, 255)
    # Corners are > 5 m away: off the floor and left black.
    assert not on_floor[0, 0] and image[0, 0].sum() == 0
