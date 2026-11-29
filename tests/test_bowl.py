"""
test_bowl.py
============

Unit tests for the parametric bowl surface (surround_bowl.bowl).
"""

import numpy as np
import pytest

from surround_bowl.bowl import BowlSurface
from surround_bowl.config import BowlParams


@pytest.fixture
def bowl() -> BowlSurface:
    """
    Bowl with non-trivial parameters.

    Inputs:  none.
    Outputs: BowlSurface.
    """
    return BowlSurface(BowlParams(flat_radius=4.0, wall_extent=6.0, wall_height=3.0,
                                  curvature=2.5, aspect_y=0.7))


def test_floor_is_flat_and_rim_has_wall_height(bowl):
    """
    z = 0 inside the flat radius and z = wall_height at the rim.

    Inputs:  bowl - fixture.
    Outputs: none (assertions).
    """
    u = np.linspace(0, 1, 37)
    floor = bowl.points(u, bowl.flat_v() * 0.99)
    rim = bowl.points(u, 1.0)
    assert np.allclose(floor[:, 2], 0.0)
    assert np.allclose(rim[:, 2], bowl.params.wall_height)
    # The footprint is an ellipse with the configured aspect ratio.
    assert np.isclose(np.abs(rim[:, 1]).max() / np.abs(rim[:, 0]).max(), 0.7, atol=1e-3)


def test_profile_is_monotonic_and_smooth(bowl):
    """
    Height never decreases outward and the floor/wall junction has no kink
    (finite-difference slope ~ 0 just outside the flat radius for p > 1).

    Inputs:  bowl - fixture.
    Outputs: none (assertions).
    """
    rho = np.linspace(0, 10, 2001)
    z = bowl.profile_height(rho)
    assert np.all(np.diff(z) >= 0)
    eps = 1e-3
    slope = (bowl.profile_height(np.array([4.0 + eps])) - bowl.profile_height(np.array([4.0]))) / eps
    assert slope[0] < 1e-3


def test_arc_length_parameterisation_is_uniform(bowl):
    """
    Equal steps in v must give (nearly) equal 3D distances along the profile.

    Inputs:  bowl - fixture.
    Outputs: none (assertions).
    """
    pts = bowl.points(0.0, np.linspace(0, 1, 401))
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert steps.std() / steps.mean() < 0.01


def test_mesh_topology_and_orientation(bowl):
    """
    Mesh arrays have consistent shapes, uv covers [0, 1]^2, and floor normals
    point up (into the bowl).

    Inputs:  bowl - fixture.
    Outputs: none (assertions).
    """
    vertices, faces, uv = bowl.mesh(32, 16)
    assert vertices.shape == (16 * 33, 3) and uv.shape == (16 * 33, 2)
    assert faces.shape == (2 * 32 * 15, 3) and faces.max() < len(vertices)
    assert uv.min() == 0.0 and uv.max() == 1.0

    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    on_floor = np.all(tri[:, :, 2] == 0, axis=1) & (np.linalg.norm(normals, axis=1) > 1e-12)
    assert np.all(normals[on_floor, 2] > 0)


def test_invalid_parameters_rejected():
    """
    Non-physical parameters raise ValueError.

    Inputs:  none.
    Outputs: none (assertions).
    """
    with pytest.raises(ValueError):
        BowlSurface(BowlParams(flat_radius=-1.0))
    with pytest.raises(ValueError):
        BowlSurface(BowlParams(curvature=0.5))


def test_floor_uv_inverts_points(bowl):
    """
    floor_uv maps floor points back to the (u, v) that generated them and
    flags points beyond the flat radius.

    Inputs:  bowl - fixture.
    Outputs: none (assertions).
    """
    rng = np.random.default_rng(3)
    u = rng.uniform(0, 1, 500)
    v = rng.uniform(0, bowl.flat_v() * 0.999, 500)
    pts = bowl.points(u, v)
    u2, v2, on_floor = bowl.floor_uv(pts[:, 0], pts[:, 1])
    assert on_floor.all()
    np.testing.assert_allclose(u2, u, atol=1e-9)
    np.testing.assert_allclose(v2, v, atol=1e-9)
    assert not bowl.floor_uv(np.array([20.0]), np.array([0.0]))[2][0]
