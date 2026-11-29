"""
blending.py
===========

Blend weights that hide the seams between neighbouring cameras.

For every bowl texel X and camera i the raw weight is

    w_i(X) = f_i(X) * (1 - theta_i(X) / theta_max_i) ** sharpness

* f_i — an image-space feather in [0, 1]. It is 0 outside the usable image
  (outside the fisheye circle, beyond the sensor edge, or on the ego-vehicle
  body given by the mask) and ramps smoothly to 1 over ``feather_px`` pixels.
  This removes hard cuts where a camera's coverage ends.
* the angular term prefers the camera that sees X closest to its optical axis
  (highest resolution, least distortion). The ``sharpness`` exponent controls
  how fast the preference switches: small values give wide cross-fades, large
  values approach a hard seam on the equal-angle curve.

Weights are normalised to sum to one wherever at least one camera sees the
texel; texels seen by no camera (under the car) get zero total weight. The
normalisation is done in the log domain: for large sharpness values the raw
weights of *all* cameras can underflow to zero in an overlap, which would
otherwise wrongly mark visible texels as unseen.
"""

import cv2
import numpy as np

from surround_bowl.camera_model import FisheyeCamera


def usable_pixel_mask(camera: FisheyeCamera, ego_mask: np.ndarray) -> np.ndarray:
    """
    Pixels that carry valid scene content.

    Inputs:  camera   - FisheyeCamera (provides the FOV cut-off).
             ego_mask - (h, w) bool, True where the ego vehicle is NOT visible.
    Outputs: (h, w) bool mask: inside the FOV circle and not on the car body.
    """
    v, u = np.mgrid[0:camera.height, 0:camera.width]
    uv = np.stack([u.ravel(), v.ravel()], axis=1).astype(np.float64)
    # FisheyeCamera.pixel_theta(uv) -> incidence angle of each pixel's ray.
    inside_fov = (camera.pixel_theta(uv) <= camera.theta_max).reshape(camera.height, camera.width)
    return inside_fov & ego_mask


def feather_map(usable: np.ndarray, feather_px: float) -> np.ndarray:
    """
    Smooth 0->1 ramp away from the border of the usable region.

    Inputs:  usable     - (h, w) bool mask of usable pixels.
             feather_px - ramp width in pixels.
    Outputs: (h, w) float32 feather values in [0, 1].
    """
    # Pad with a zero ring so the sensor edge also counts as a border.
    padded = np.pad(usable.astype(np.uint8), 1)
    # cv2.distanceTransform(binary, DIST_L2, 5) -> float32 Euclidean distance of
    # every non-zero pixel to the nearest zero pixel.
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    ramp = np.clip(distance / max(feather_px, 1e-6), 0.0, 1.0)
    # Smoothstep gives a C1 transition (no visible Mach bands at the ramp ends).
    return (ramp * ramp * (3.0 - 2.0 * ramp)).astype(np.float32)


def texture_feathers(cameras: list, luts: list, ego_masks: dict, feather_px: float) -> np.ndarray:
    """
    Image-space feathers of every camera resampled onto the bowl texture.

    Inputs:  cameras    - list of FisheyeCamera.
             luts       - list of CameraLUT (same order).
             ego_masks  - dict camera name -> (h, w) bool ego mask.
             feather_px - feather width in pixels.
    Outputs: (N, H, W) float32 feather values f_i(X) in [0, 1].
    """
    feathers = []
    for camera, lut in zip(cameras, luts):
        usable = usable_pixel_mask(camera, ego_masks[camera.name])
        # CameraLUT.sample(map) -> bilinear resampling of the map onto the bowl.
        feathers.append(np.where(lut.valid, lut.sample(feather_map(usable, feather_px)), 0.0))
    return np.stack(feathers).astype(np.float32)


def compute_blend_weights(luts: list, feathers: np.ndarray, sharpness: float):
    """
    Normalised per-camera blend weights over the bowl texture.

    Inputs:  luts      - list of CameraLUT.
             feathers  - (N, H, W) texture-space feathers (texture_feathers).
             sharpness - exponent of the angular preference term.
    Outputs: (weights, coverage)
             weights  - (N, H, W) float32, sums to 1 where covered.
             coverage - (H, W) bool, True where at least one camera sees the
                        texel.
    """
    # log w_i = log f_i + p * log(1 - theta_i / theta_max); -inf where unusable.
    log_w = np.full((len(luts),) + feathers.shape[1:], -np.inf, dtype=np.float32)
    for i, (lut, feather) in enumerate(zip(luts, feathers)):
        usable = feather > 0
        angular = np.clip(1.0 - lut.theta_ratio[usable], 1e-6, 1.0)
        log_w[i][usable] = np.log(feather[usable]) + sharpness * np.log(angular)

    best = log_w.max(axis=0)
    coverage = np.isfinite(best)
    # Subtracting the per-texel maximum keeps exp() in range (soft-max trick).
    shifted = np.exp(log_w - np.where(coverage, best, 0.0))
    weights = shifted / np.maximum(shifted.sum(axis=0), 1e-30)
    weights = np.where(coverage, weights, 0.0).astype(np.float32)
    return weights, coverage


def weight_visualisation(weights: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """
    Colour-code which camera contributes where (for debugging/reporting).

    Inputs:  weights - (N, H, W) normalised blend weights.
             colors  - (N, 3) RGB colour per camera, values in [0, 255].
    Outputs: (H, W, 3) uint8 image; overlaps appear as mixed colours.
    """
    image = np.tensordot(weights.transpose(1, 2, 0), colors.astype(np.float32), axes=1)
    return np.clip(image, 0, 255).astype(np.uint8)
