"""
textures.py
===========

Procedural albedo (surface colour) functions for the synthetic scene.

All functions are vectorised over N query points and return linear-light RGB
reflectance in [0, 1] as (N, 3) float32 arrays. The ground texture is designed
to make surround-view artifacts easy to judge: straight lane lines and parking
bays reveal geometric misregistration, a checkerboard and a ring around the
start position reveal seam alignment, and large uniform asphalt areas reveal
exposure differences between cameras.
"""

import numpy as np

# Paint colours (linear RGB reflectance).
_ASPHALT = np.array([0.16, 0.16, 0.17], dtype=np.float32)
_WHITE = np.array([0.80, 0.80, 0.78], dtype=np.float32)
_YELLOW = np.array([0.80, 0.60, 0.05], dtype=np.float32)
_RED = np.array([0.70, 0.07, 0.05], dtype=np.float32)
_BLUE = np.array([0.08, 0.20, 0.60], dtype=np.float32)
_BLACK = np.array([0.03, 0.03, 0.03], dtype=np.float32)


def value_noise(x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """
    Smooth 2D lattice value noise.

    Inputs:  x, y - (N,) coordinates in noise-lattice units.
             seed - integer seed selecting an independent noise field.
    Outputs: (N,) float32 noise values in [0, 1].
    """
    xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - xi, y - yi
    # Quintic fade curve gives C2-continuous interpolation between lattice points.
    sx = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    sy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)

    def lattice(ix, iy):
        # Integer hash -> pseudo-random value in [0, 1) per lattice point.
        h = (ix * 374761393 + iy * 668265263 + seed * 1013904223) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
        return (h & 0xFFFF) / 65535.0

    top = lattice(xi, yi) * (1 - sx) + lattice(xi + 1, yi) * sx
    bottom = lattice(xi, yi + 1) * (1 - sx) + lattice(xi + 1, yi + 1) * sx
    return (top * (1 - sy) + bottom * sy).astype(np.float32)


def _near_multiple(values: np.ndarray, period: float, half_width: float) -> np.ndarray:
    """
    True where a coordinate lies within half_width of a multiple of period.

    Inputs:  values     - (N,) coordinates.
             period     - spacing of the lines.
             half_width - half line width.
    Outputs: (N,) bool.
    """
    offset = np.abs(values - period * np.round(values / period))
    return offset < half_width


def ground_albedo(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Parking-lot ground texture.

    Inputs:  x, y - (N,) world coordinates on the ground plane (m).
    Outputs: (N, 3) float32 linear RGB albedo.
    """
    grain = 0.75 + 0.35 * value_noise(x * 1.5, y * 1.5, 1) + 0.15 * value_noise(x * 9.0, y * 9.0, 2)
    color = _ASPHALT[None, :] * grain[:, None]
    ay = np.abs(y)

    # Dashed lane lines at y = +-1.8 m (3 m dash, 3 m gap).
    dashes = (np.abs(ay - 1.8) < 0.06) & (np.mod(x, 6.0) < 3.0)
    # Solid road edges at |y| = 5.4 m.
    edges = np.abs(ay - 5.4) < 0.08
    # Perpendicular parking bays (2.6 m wide, 5 m deep) on both sides.
    in_bays = (ay > 5.4) & (ay < 10.4)
    bays = (in_bays & _near_multiple(x, 2.6, 0.06)) | (np.abs(ay - 10.4) < 0.06)
    # Zebra crossing ahead of the start position.
    zebra = (x > 7.0) & (x < 10.0) & (ay < 5.3) & (np.mod(y, 1.0) < 0.5)
    white = dashes | edges | bays | zebra
    color[white] = _WHITE

    # Disabled-parking bay painted blue (one bay on the left side).
    blue_bay = (y > 5.5) & (y < 10.3) & (x > 2.66) & (x < 5.14)
    color[blue_bay] = _BLUE

    # Yellow diagonal hatching (no-parking box) on the right side.
    hatch_area = (x > -4.0) & (x < 0.0) & (y > -5.2) & (y < -3.4)
    hatch = hatch_area & (np.mod(x + y, 0.8) < 0.3)
    hatch_frame = hatch_area & ((x < -3.9) | (x > -0.1) | (y < -5.1) | (y > -3.5))
    color[hatch | hatch_frame] = _YELLOW

    # Checkerboard mat behind the start position (0.5 m squares).
    board = (x > -10.0) & (x < -6.0) & (ay < 2.0)
    parity = (np.floor(x / 0.5) + np.floor(y / 0.5)).astype(np.int64) % 2 == 0
    color[board & parity] = _WHITE
    color[board & ~parity] = _BLACK

    # Red ring of radius 3.2 m around the start position.
    ring = np.abs(np.hypot(x, y) - 3.2) < 0.07
    color[ring] = _RED
    return color.astype(np.float32)


def checker_albedo(points: np.ndarray, base: np.ndarray, cell: float = 0.5) -> np.ndarray:
    """
    Solid-texture checkerboard modulating a base colour.

    Inputs:  points - (N, 3) surface points (m).
             base   - (3,) linear RGB base colour.
             cell   - checker cell size (m).
    Outputs: (N, 3) float32 linear RGB albedo.
    """
    cells = np.floor(points / cell).astype(np.int64).sum(axis=1) % 2
    shade = np.where(cells == 0, 1.0, 0.7)
    return (base[None, :] * shade[:, None]).astype(np.float32)


def banded_albedo(z: np.ndarray, base: np.ndarray, band: float = 0.25) -> np.ndarray:
    """
    Horizontal white bands (traffic bollards, cones, pedestrians' clothing).

    Inputs:  z    - (N,) heights (m).
             base - (3,) linear RGB base colour.
             band - band height (m).
    Outputs: (N, 3) float32 linear RGB albedo.
    """
    stripe = np.mod(z, 2 * band) < band
    color = np.repeat(base[None, :], z.shape[0], axis=0)
    color[stripe] = _WHITE
    return color.astype(np.float32)


def facade_albedo(arc: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    Building facade with a regular window grid.

    Inputs:  arc - (N,) horizontal position along the facade (m).
             z   - (N,) height above ground (m).
    Outputs: (N, 3) float32 linear RGB albedo.
    """
    brick = np.array([0.45, 0.25, 0.18], dtype=np.float32)
    window = np.array([0.10, 0.13, 0.18], dtype=np.float32)
    grain = 0.85 + 0.3 * value_noise(arc * 0.7, z * 0.7, 3)
    color = brick[None, :] * grain[:, None]
    is_window = (np.mod(arc, 4.0) < 1.6) & (np.mod(z, 3.5) > 1.2) & (np.mod(z, 3.5) < 3.0) & (z > 3.0)
    color[is_window] = window
    return color.astype(np.float32)


def sky_radiance(directions: np.ndarray) -> np.ndarray:
    """
    Simple sky gradient (radiance, not albedo — it is not lit).

    Inputs:  directions - (N, 3) unit view directions.
    Outputs: (N, 3) float32 linear RGB radiance.
    """
    horizon = np.array([0.80, 0.85, 0.95], dtype=np.float32)
    zenith = np.array([0.30, 0.45, 0.85], dtype=np.float32)
    t = np.clip(directions[:, 2], 0.0, 1.0)[:, None] ** 0.6
    return (horizon * (1 - t) + zenith * t).astype(np.float32)
