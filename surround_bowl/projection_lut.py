"""
projection_lut.py
=================

Texture mapping step of the bowl method: bowl texel -> camera pixel tables.

Because the rig calibration and the bowl geometry are fixed, the projection of
every bowl texel into every camera is computed once and stored as a look-up
table (LUT). Per frame, texturing the bowl then reduces to one ``cv2.remap``
per camera, which is how production surround-view systems reach real time.

For each camera the LUT stores
    * remap maps (fixed-point, for fast bilinear sampling),
    * the incidence angle ratio theta / theta_max (used for blending),
    * a validity mask (texel inside the camera's FOV and image).
"""

from dataclasses import dataclass

import cv2
import numpy as np

from surround_bowl.camera_model import FisheyeCamera


@dataclass
class CameraLUT:
    """
    Pre-computed sampling information of one camera over the bowl texture.

    Attributes:
        name        - camera name.
        map1, map2  - fixed-point remap maps from cv2.convertMaps.
        theta_ratio - (H, W) float32, incidence angle / theta_max (0 = optical
                      axis, 1 = FOV border).
        valid       - (H, W) bool, texel projects inside FOV and image.
    """

    name: str
    map1: np.ndarray
    map2: np.ndarray
    theta_ratio: np.ndarray
    valid: np.ndarray

    def sample(self, image: np.ndarray, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        """
        Resample a camera image (or any per-pixel map) onto the bowl texture.

        Inputs:  image         - (h, w[, C]) array in the camera's pixel grid.
                 interpolation - OpenCV interpolation flag.
        Outputs: (H, W[, C]) array in texture space; invalid texels are 0.
        """
        # cv2.remap(src, map1, map2, interp, border) -> dst where
        # dst[y, x] = src(map(x, y)); out-of-image samples take borderValue 0.
        return cv2.remap(image, self.map1, self.map2, interpolation,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def build_camera_lut(camera: FisheyeCamera, texel_points: np.ndarray, chunk_rows: int = 128) -> CameraLUT:
    """
    Project the bowl texel grid into one camera.

    Inputs:  camera       - calibrated FisheyeCamera.
             texel_points - (H, W, 3) bowl points from BowlSurface.texel_grid.
             chunk_rows   - texture rows projected per batch (bounds memory).
    Outputs: CameraLUT for this camera.
    """
    height, width, _ = texel_points.shape
    map_x = np.full((height, width), -1.0, dtype=np.float32)
    map_y = np.full((height, width), -1.0, dtype=np.float32)
    theta_ratio = np.ones((height, width), dtype=np.float32)
    valid = np.zeros((height, width), dtype=bool)

    for row in range(0, height, chunk_rows):
        rows = slice(row, min(row + chunk_rows, height))
        block = texel_points[rows].reshape(-1, 3)
        # FisheyeCamera.project(points) -> (uv pixels, incidence angle, valid mask).
        uv, theta, ok = camera.project(block)
        shape = (rows.stop - rows.start, width)
        # Invalid texels point outside the image so remap returns 0 there.
        map_x[rows] = np.where(ok, uv[:, 0], -1.0).reshape(shape)
        map_y[rows] = np.where(ok, uv[:, 1], -1.0).reshape(shape)
        theta_ratio[rows] = np.minimum(theta / camera.theta_max, 1.0).reshape(shape)
        valid[rows] = ok.reshape(shape)

    # cv2.convertMaps(map_x, map_y, CV_16SC2) -> (map1, map2) fixed-point maps
    # that make cv2.remap roughly 2x faster than float maps.
    map1, map2 = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)
    return CameraLUT(camera.name, map1, map2, theta_ratio, valid)


def build_luts(cameras: list, texel_points: np.ndarray) -> list:
    """
    Build LUTs for every camera of the rig.

    Inputs:  cameras      - list of FisheyeCamera.
             texel_points - (H, W, 3) bowl texel points.
    Outputs: list of CameraLUT in the same order as ``cameras``.
    """
    return [build_camera_lut(cam, texel_points) for cam in cameras]
