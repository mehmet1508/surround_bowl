"""
bev.py
======

Bird's-eye-view (BEV) utilities.

* ``BevCamera`` - the pinhole camera that looks straight down on the vehicle
  (SynWoodScape provides ground-truth images from such a camera).
* ``render_floor_view`` - resamples the stitched bowl texture into that
  camera, i.e. the classic 2D top-down surround view, so that it can be
  compared pixel by pixel with the reference image.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from surround_bowl.bowl import BowlSurface


@dataclass
class BevCamera:
    """
    Pinhole camera looking straight down from above the vehicle origin.

    Attributes:
        size     - image width = height in pixels.
        fov_deg  - horizontal field of view (CARLA default 90 deg).
        height_m - height above the ground plane (m).
    Image right = vehicle right (-y), image up = vehicle forward (+x).
    """

    size: int = 1024
    fov_deg: float = 90.0
    height_m: float = 15.0

    @property
    def focal(self) -> float:
        """
        Inputs:  none.
        Outputs: focal length in pixels.
        """
        return (self.size / 2.0) / np.tan(np.deg2rad(self.fov_deg) / 2.0)

    def ground_to_pixels(self, xy: np.ndarray) -> np.ndarray:
        """
        Pixel coordinates of ground points (z = 0).

        Inputs:  xy - (N, 2) ground points in the vehicle frame (m).
        Outputs: (N, 2) BEV pixel coordinates (u, v).
        """
        centre = (self.size - 1) / 2.0
        scale = self.focal / self.height_m
        return np.stack([centre - xy[:, 1] * scale, centre - xy[:, 0] * scale], axis=1)

    def pixel_ground_grid(self) -> np.ndarray:
        """
        Ground point seen by every BEV pixel (ignoring objects).

        Inputs:  none.
        Outputs: (size, size, 2) array of (x, y) in metres.
        """
        centre = (self.size - 1) / 2.0
        scale = self.height_m / self.focal
        v, u = np.mgrid[0:self.size, 0:self.size].astype(np.float64)
        return np.stack([-(v - centre) * scale, -(u - centre) * scale], axis=-1)


def render_floor_view(texture: np.ndarray, bowl: BowlSurface, bev: BevCamera):
    """
    Top-down rendering of the bowl floor in the BEV camera's geometry.

    Inputs:  texture - (H, W, 3) uint8 bowl texture (row 0 = bowl centre).
             bowl    - BowlSurface the texture belongs to.
             bev     - BevCamera defining the output view.
    Outputs: (image, on_floor)
             image    - (S, S, 3) uint8 rendering (black off the floor).
             on_floor - (S, S) bool, pixel lies on the flat floor.
    """
    ground = bev.pixel_ground_grid().reshape(-1, 2)
    # BowlSurface.floor_uv(x, y) -> texture coordinates of floor points.
    u, v, on_floor = bowl.floor_uv(ground[:, 0], ground[:, 1])
    height, width = texture.shape[:2]
    shape = (bev.size, bev.size)
    # Texel centres sit at (j + 0.5) / W, hence the -0.5 pixel shift.
    map_x = (u * width - 0.5).reshape(shape).astype(np.float32)
    map_y = np.where(on_floor, v * height - 0.5, -1.0).reshape(shape).astype(np.float32)
    # cv2.remap with BORDER_WRAP handles the azimuth seam at u = 0 / 1.
    image = cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    on_floor = on_floor.reshape(shape)
    image[~on_floor] = 0
    return image, on_floor
