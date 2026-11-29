"""
extrinsic_refinement.py
=======================

Refine a camera's extrinsics by aligning its lane markings with a
bird's-eye-view (BEV) reference — used to verify / fine-tune dataset
calibration.

For each observation (a frame) we take the camera pixels labelled as road
lines, cast their rays onto the ground plane z = 0, map the hits into the BEV
image and look up the distance to the nearest BEV road-line pixel (a chamfer
distance, via a pre-computed distance transform). The mean distance in BEV
pixels is minimised over a rotation correction (rotation vector) and a
position correction with Powell's derivative-free method.

The cost is robust to objects and parallax because only flat road paint is
used, and it is truncated at ``clip_px`` so outliers cannot dominate.
"""

import copy
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from surround_bowl.camera_model import FisheyeCamera


@dataclass
class LaneObservation:
    """
    Lane-line evidence of one frame for one camera.

    Attributes:
        pixels       - (N, 2) camera pixel coordinates labelled as road line.
        bev_distance - (S, S) float32 distance (BEV pixels) to the nearest
                       BEV road-line pixel, truncated at clip_px.
    """

    pixels: np.ndarray
    bev_distance: np.ndarray


def bev_distance_map(bev_labels: np.ndarray, class_id: int, clip_px: float) -> np.ndarray:
    """
    Truncated distance transform of one BEV class.

    Inputs:  bev_labels - (S, S) uint8 BEV class-id image.
             class_id   - class to measure the distance to.
             clip_px    - truncation distance in pixels.
    Outputs: (S, S) float32 distances.
    """
    # cv2.distanceTransform(binary, DIST_L2, 5) -> distance of non-zero pixels
    # to the nearest zero pixel; zeros are placed on the class pixels.
    distance = cv2.distanceTransform((bev_labels != class_id).astype(np.uint8), cv2.DIST_L2, 5)
    return np.minimum(distance, clip_px).astype(np.float32)


def lane_pixels(camera: FisheyeCamera, labels: np.ndarray, class_id: int, max_theta_deg: float,
                max_points: int, rng: np.random.Generator) -> np.ndarray:
    """
    Sample camera pixels of one class within a central cone of the lens.

    Inputs:  camera        - FisheyeCamera.
             labels        - (H, W) class-id image of the camera.
             class_id      - road-line class id.
             max_theta_deg - ignore pixels beyond this incidence angle (the
                             lens periphery is low resolution).
             max_points    - random subsample size.
             rng           - random generator.
    Outputs: (N, 2) float64 pixel coordinates.
    """
    v, u = np.nonzero(labels == class_id)
    pixels = np.stack([u, v], axis=1).astype(np.float64)
    # FisheyeCamera.pixel_theta(uv) -> incidence angle of each pixel's ray.
    pixels = pixels[camera.pixel_theta(pixels) < np.deg2rad(max_theta_deg)]
    if len(pixels) > max_points:
        pixels = pixels[rng.choice(len(pixels), max_points, replace=False)]
    return pixels


def chamfer_cost(camera: FisheyeCamera, observations: list, bev, clip_px: float) -> float:
    """
    Mean truncated distance between projected and reference lane lines.

    Inputs:  camera       - FisheyeCamera with the extrinsics to evaluate.
             observations - list of LaneObservation.
             bev          - object with ``ground_to_pixels`` (BevCamera).
             clip_px      - cost of rays that miss the ground or the BEV.
    Outputs: mean cost in BEV pixels.
    """
    total, count = 0.0, 0
    for obs in observations:
        count += len(obs.pixels)
        # FisheyeCamera.unproject(uv) -> unit rays in the vehicle frame.
        rays = camera.unproject(obs.pixels)
        down = rays[:, 2] < -1e-3
        total += clip_px * np.count_nonzero(~down)
        if not down.any():
            continue
        hits = camera.position + (-camera.position[2] / rays[down, 2])[:, None] * rays[down]
        uv = bev.ground_to_pixels(hits[:, :2]).astype(np.float32)
        # cv2.remap samples the distance map at the hit pixels (bilinear);
        # hits outside the BEV image get the border value clip_px.
        values = cv2.remap(obs.bev_distance, uv[None, :, 0], uv[None, :, 1], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=clip_px)
        total += float(values.sum())
    return total / max(count, 1)


def refine_extrinsics(camera: FisheyeCamera, observations: list, bev, clip_px: float = 40.0,
                      restarts: int = 3, seed: int = 0):
    """
    Minimise the chamfer cost over rotation and position corrections.

    Inputs:  camera       - FisheyeCamera providing intrinsics and the start
                            extrinsics (not modified).
             observations - list of LaneObservation.
             bev          - BevCamera.
             clip_px      - truncation of the per-point cost.
             restarts     - number of optimiser runs (first from the start
                            pose, the others from random perturbations).
             seed         - RNG seed for the perturbations.
    Outputs: (refined camera copy, cost before, cost after,
              rotation change in degrees, position change in metres).
    """
    work = copy.deepcopy(camera)
    start_rotation, start_position = camera.rotation.copy(), camera.position.copy()

    def objective(params: np.ndarray) -> float:
        # params = [rotation vector (3), position offset (3)]
        work.rotation = Rotation.from_rotvec(params[:3]).as_matrix() @ start_rotation
        work.position = start_position + params[3:]
        return chamfer_cost(work, observations, bev, clip_px)

    rng = np.random.default_rng(seed)
    before = objective(np.zeros(6))
    best = None
    for attempt in range(restarts):
        x0 = np.zeros(6) if attempt == 0 else np.r_[rng.normal(0, 0.1, 3), rng.normal(0, 0.05, 3)]
        # scipy.optimize.minimize(f, x0, method="Powell") -> OptimizeResult
        # with the minimiser .x and the minimum .fun (derivative free).
        result = minimize(objective, x0, method="Powell",
                          options={"maxiter": 4000, "xtol": 1e-4, "ftol": 1e-5})
        if best is None or result.fun < best.fun:
            best = result

    refined = copy.deepcopy(camera)
    refined.rotation = Rotation.from_rotvec(best.x[:3]).as_matrix() @ start_rotation
    refined.position = start_position + best.x[3:]
    return (refined, before, float(best.fun),
            float(np.degrees(np.linalg.norm(best.x[:3]))), float(np.linalg.norm(best.x[3:])))
