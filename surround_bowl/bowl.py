"""
bowl.py
=======

Parametric 3D bowl surface — the projection surface of the surround view.

The bowl is a surface of revolution (optionally squashed into an ellipse) made
of a flat ground disc of radius R that curves upward into walls:

    z(rho) = 0                                  rho <= R
    z(rho) = H * ((rho - R) / W) ** p           R < rho <= R + W

where rho is the (elliptical) radial distance, H the wall height, W the
horizontal wall extent and p the curvature exponent.

The surface is parameterised by (u, v) in [0, 1]^2:
    u - azimuth, phi = 2 pi u (0 = vehicle forward, counter-clockwise = left)
    v - normalised arc length along the profile from the centre to the rim

Using arc length (instead of rho) for v distributes texels uniformly over the
floor *and* the walls, so the steep wall part is not under-sampled.

The same parameterisation provides
    * a coarse render mesh (vertices, triangles, texture coordinates), and
    * a dense texel grid — the 3D point behind every texel of the bowl texture,
      which projection_lut.py projects into the cameras.
"""

import numpy as np

from surround_bowl.config import BowlParams


class BowlSurface:
    """
    Parametric bowl with arc-length radial parameterisation.

    Public attributes:
        params     - BowlParams used to build the surface.
        arc_length - total profile length from the centre to the rim (m).
    """

    # Number of samples used to tabulate the profile arc length.
    _PROFILE_SAMPLES = 4096

    def __init__(self, params: BowlParams):
        """
        Tabulate the profile so that arc length -> radius lookups are cheap.

        Inputs:  params - BowlParams describing the bowl shape.
        Outputs: none.
        """
        if params.flat_radius <= 0 or params.wall_extent <= 0 or params.wall_height < 0:
            raise ValueError("Bowl radius/extent must be > 0 and wall height >= 0")
        if params.curvature < 1.0:
            raise ValueError("curvature must be >= 1 (smaller values give a kink at the rim)")
        self.params = params

        rim_radius = params.flat_radius + params.wall_extent
        self._rho_table = np.linspace(0.0, rim_radius, self._PROFILE_SAMPLES)
        z_table = self.profile_height(self._rho_table)
        segment = np.hypot(np.diff(self._rho_table), np.diff(z_table))
        self._arc_table = np.concatenate([[0.0], np.cumsum(segment)])
        self.arc_length = float(self._arc_table[-1])

    # ------------------------------------------------------------------ #
    # Profile
    # ------------------------------------------------------------------ #
    def profile_height(self, rho: np.ndarray) -> np.ndarray:
        """
        Height of the bowl at a given radial distance.

        Inputs:  rho - radial distances (m), any shape.
        Outputs: heights z (m), same shape.
        """
        p = self.params
        d = np.clip((rho - p.flat_radius) / p.wall_extent, 0.0, None)
        return p.wall_height * d ** p.curvature

    def radius_from_v(self, v: np.ndarray) -> np.ndarray:
        """
        Convert normalised arc length into radial distance.

        Inputs:  v - normalised arc length in [0, 1], any shape.
        Outputs: radial distance rho (m), same shape.
        """
        return np.interp(np.asarray(v) * self.arc_length, self._arc_table, self._rho_table)

    def flat_v(self) -> float:
        """
        Normalised arc length at which the flat floor ends.

        Inputs:  none.
        Outputs: v value in (0, 1).
        """
        return self.params.flat_radius / self.arc_length

    # ------------------------------------------------------------------ #
    # Surface evaluation
    # ------------------------------------------------------------------ #
    def points(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """
        Evaluate 3D surface points for parameter arrays.

        Inputs:  u, v - broadcastable arrays of surface parameters in [0, 1].
        Outputs: array of shape broadcast(u, v).shape + (3,) with xyz (m).
        """
        u, v = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64))
        phi = 2.0 * np.pi * u
        rho = self.radius_from_v(v)
        x = rho * np.cos(phi)
        y = self.params.aspect_y * rho * np.sin(phi)
        z = self.profile_height(rho)
        return np.stack([x, y, z], axis=-1)

    def texel_grid(self, width: int, height: int) -> np.ndarray:
        """
        3D points at the centre of every texel of the bowl texture.

        Row i corresponds to v = (i + 0.5) / height (row 0 = bowl centre,
        last row = rim); column j to u = (j + 0.5) / width.

        Inputs:  width, height - texture resolution.
        Outputs: (height, width, 3) float64 array of points.
        """
        u = (np.arange(width) + 0.5) / width
        v = (np.arange(height) + 0.5) / height
        return self.points(u[None, :], v[:, None])

    def ground_texel_mask(self, height: int) -> np.ndarray:
        """
        Which texture rows lie on the flat floor.

        Inputs:  height - texture radial resolution.
        Outputs: (height,) bool array, True for rows on the ground plane.
        """
        v = (np.arange(height) + 0.5) / height
        return v <= self.flat_v()

    def floor_uv(self, x: np.ndarray, y: np.ndarray):
        """
        Texture coordinates of ground points (inverse of ``points`` on the
        flat floor, where arc length equals radial distance).

        Inputs:  x, y - arrays of ground coordinates (m), same shape.
        Outputs: (u, v, on_floor) arrays of the same shape; on_floor is True
                 where the point lies inside the flat floor.
        """
        rho = np.hypot(x, y / self.params.aspect_y)
        phi = np.arctan2(y / self.params.aspect_y, x)
        u = np.mod(phi / (2.0 * np.pi), 1.0)
        v = rho / self.arc_length
        return u, v, rho <= self.params.flat_radius

    def mesh(self, n_u: int, n_v: int):
        """
        Build a triangle mesh of the bowl with texture coordinates.

        The azimuth seam is closed by duplicating the first vertex column at
        u = 1 so that texture coordinates do not wrap inside a triangle.

        Inputs:  n_u - number of vertex columns around the bowl (>= 3).
                 n_v - number of vertex rows from centre to rim (>= 2).
        Outputs: (vertices, faces, uv)
                 vertices - (n_v * (n_u + 1), 3) float64 positions.
                 faces    - (M, 3) int64 triangle vertex indices.
                 uv       - (n_v * (n_u + 1), 2) float64 texture coordinates,
                            u = azimuth, v = normalised arc length.
        """
        u = np.linspace(0.0, 1.0, n_u + 1)
        v = np.linspace(0.0, 1.0, n_v)
        uu, vv = np.meshgrid(u, v)  # shape (n_v, n_u + 1)
        vertices = self.points(uu, vv).reshape(-1, 3)
        uv = np.stack([uu.ravel(), vv.ravel()], axis=1)

        cols = n_u + 1
        r, c = np.meshgrid(np.arange(n_v - 1), np.arange(n_u), indexing="ij")
        i00 = (r * cols + c).ravel()
        i01 = i00 + 1
        i10 = i00 + cols
        i11 = i10 + 1
        # Two triangles per quad, wound so that normals point into the bowl
        # (towards the viewer standing inside it).
        faces = np.concatenate(
            [np.stack([i00, i11, i01], axis=1), np.stack([i00, i10, i11], axis=1)]
        )
        return vertices, faces, uv
