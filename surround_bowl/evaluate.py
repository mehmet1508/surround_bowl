"""
evaluate.py
===========

Quantitative checks of the bowl pipeline on a dataset with known calibration.

Metrics (all computed on the flat-floor overlap texels, where the bowl equals
the true geometry and two cameras must agree):

    * photometric seam error - mean |I_i - I_j| between overlapping cameras,
      with and without gain compensation;
    * recovered vs. ground-truth gains - relative gains (w.r.t. the front
      camera) estimated by photometric.py compared with the gains used when
      the synthetic images were rendered (converted to gamma space);
    * registration score - normalised cross-correlation of image gradients
      between overlapping cameras (1 = perfectly aligned structure), for the
      exact calibration and for a deliberately perturbed one;
    * timings of the one-off pre-computation and of per-frame stitching;
    * if the dataset ships ground-truth bird's-eye views (SynWoodScape), the
      stitched floor rendered in the same top-down camera is compared with
      them on ground-class pixels (gradient NCC and mean absolute error).

Usage:
    python -m surround_bowl.evaluate --dataset data/synthetic --out out/metrics.json
"""

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from surround_bowl.bev import BevCamera, render_floor_view
from surround_bowl.config import load_config
from surround_bowl.dataset import SurroundDataset
from surround_bowl.geometry import rotation_z
from surround_bowl.photometric import overlap_error
from surround_bowl.stitcher import SurroundViewStitcher

_GAMMA = 2.2  # encoding gamma of the synthetic images
# Semantic classes of flat ground in the BEV labels (CARLA palette): road line,
# road, sidewalk, ground, terrain. Only there does the bowl floor match reality.
_GROUND_CLASSES = (6, 7, 8, 14, 20)


def gradient_ncc(warped: list, pairs: list) -> float:
    """
    Mean normalised cross-correlation of gradient magnitudes in overlaps.

    Gradients make the score insensitive to exposure differences, so it only
    measures geometric alignment.

    Inputs:  warped - list of N (H, W, 3) uint8 images in texture space.
             pairs  - GainCompensator.pairs (i, j, flat texel indices).
    Outputs: average NCC over camera pairs in [-1, 1].
    """
    grads = []
    for image in warped:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        # cv2.Sobel(img, depth, dx, dy) -> directional derivative image.
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        grads.append(np.hypot(gx, gy).ravel())
    scores = []
    for i, j, idx in pairs:
        a, b = grads[i][idx], grads[j][idx]
        a, b = a - a.mean(), b - b.mean()
        scores.append(float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12)))
    return float(np.mean(scores)) if scores else float("nan")


def blurred_gradient(image: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """
    Gradient magnitude of a lightly blurred grayscale image.

    Inputs:  image - (H, W, 3) uint8 RGB image.
             sigma - Gaussian blur (pixels) to tolerate sub-pixel offsets.
    Outputs: (H, W) float32 gradient magnitude.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # cv2.GaussianBlur(img, (0, 0), sigma) -> blurred image (kernel from sigma).
    gray = cv2.GaussianBlur(gray, (0, 0), sigma)
    return np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))


def masked_ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """
    Normalised cross-correlation of two images inside a mask.

    Inputs:  a, b - (H, W) float arrays; mask - (H, W) bool.
    Outputs: NCC in [-1, 1] (nan if the mask is empty).
    """
    if not mask.any():
        return float("nan")
    x, y = a[mask] - a[mask].mean(), b[mask] - b[mask].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-12))


def bev_comparison(dataset: SurroundDataset, stitcher: SurroundViewStitcher, frame: int, bev: BevCamera):
    """
    Compare the stitched floor with the ground-truth BEV image of a frame.

    Inputs:  dataset  - SurroundDataset with reference/bev and bev_labels.
             stitcher - initialised SurroundViewStitcher.
             frame    - frame index.
             bev      - BevCamera of the reference images.
    Outputs: (metrics dict, ours (S, S, 3), reference (S, S, 3), mask (S, S))
             or None if the frame has no reference.
    """
    reference = dataset.load_reference(frame, "bev")
    labels = dataset.load_reference(frame, "bev_labels", grayscale=True)
    if reference is None or labels is None:
        return None
    texture = stitcher.stitch(dataset.load_frame(frame)).texture
    # render_floor_view(texture, bowl, bev) -> (top-down image, on-floor mask).
    ours, on_floor = render_floor_view(texture, stitcher.bowl, bev)
    covered, _ = render_floor_view(stitcher.coverage.astype(np.uint8), stitcher.bowl, bev)
    mask = on_floor & (covered > 0) & np.isin(labels, _GROUND_CLASSES)
    metrics = {
        "gradient_ncc": masked_ncc(blurred_gradient(ours), blurred_gradient(reference), mask),
        "mean_abs_error": float(np.abs(ours[mask].astype(np.float64) - reference[mask]).mean()),
        "pixels": int(mask.sum()),
    }
    return metrics, ours, reference, mask


def relative_gains(gains: np.ndarray, reference: int = 0) -> np.ndarray:
    """
    Express per-camera gains relative to a reference camera.

    Inputs:  gains     - (N, 3) RGB gains.
             reference - index of the reference camera.
    Outputs: (N, 3) gains divided by the reference camera's gains.
    """
    return gains / gains[reference]


def expected_compensation(dataset: SurroundDataset):
    """
    Ideal compensation gains derived from the rendering ground truth.

    Inputs:  dataset - SurroundDataset whose metadata holds
                       "ground_truth_exposure_gains" (linear-light gains).
    Outputs: (N, 3) relative compensation gains in gamma space, or None if
             the dataset has no ground truth.
    """
    truth = dataset.metadata.get("ground_truth_exposure_gains")
    if not truth:
        return None
    applied = np.array([truth[cam.name] for cam in dataset.cameras], dtype=np.float64)
    # A linear gain g becomes g^(1/gamma) after encoding; compensation inverts it.
    return relative_gains(1.0 / applied ** (1.0 / _GAMMA))


def perturbed_cameras(cameras: list, name: str, yaw_deg: float) -> list:
    """
    Copy of the rig with one camera's yaw changed (calibration error model).

    Inputs:  cameras - list of FisheyeCamera.
             name    - camera to perturb.
             yaw_deg - yaw error in degrees (rotation about world z).
    Outputs: new list of FisheyeCamera.
    """
    result = copy.deepcopy(cameras)
    for cam in result:
        if cam.name == name:
            cam.rotation = rotation_z(np.deg2rad(yaw_deg)) @ cam.rotation
    return result


def evaluate(dataset: SurroundDataset, config, perturb_camera: str, perturb_deg: float) -> dict:
    """
    Compute all metrics on every frame of a dataset.

    Inputs:  dataset        - SurroundDataset.
             config         - AppConfig.
             perturb_camera - camera whose yaw is perturbed for the
                              registration-sensitivity test.
             perturb_deg    - yaw perturbation in degrees.
    Outputs: dictionary of metrics (JSON serialisable).
    """
    stitcher = SurroundViewStitcher(dataset.cameras, dataset.masks, config)
    pairs = stitcher.gain_compensator.pairs
    names = [cam.name for cam in dataset.cameras]

    err_off, err_on, ncc, times, rel = [], [], [], [], []
    for frame in range(dataset.num_frames):
        result = stitcher.stitch(dataset.load_frame(frame), photometric=True)
        # overlap_error(warped, pairs, gains) -> mean abs difference (8-bit).
        err_off.append(overlap_error(result.warped, pairs))
        err_on.append(overlap_error(result.warped, pairs, result.gains))
        ncc.append(gradient_ncc(result.warped, pairs))
        times.append(result.seconds)
        rel.append(relative_gains(result.gains))

    # Registration sensitivity: same images, deliberately wrong calibration.
    bad = SurroundViewStitcher(perturbed_cameras(dataset.cameras, perturb_camera, perturb_deg),
                               dataset.masks, config)
    bad_ncc = gradient_ncc(bad.warp(dataset.load_frame(0)), bad.gain_compensator.pairs)

    metrics = {
        "frames": dataset.num_frames,
        "overlap_pairs": [f"{names[i]}-{names[j]} ({idx.size} texels)" for i, j, idx in pairs],
        "seam_error_no_gain": float(np.mean(err_off)),
        "seam_error_with_gain": float(np.mean(err_on)),
        "registration_ncc_exact": float(np.mean(ncc)),
        f"registration_ncc_{perturb_camera}_yaw_{perturb_deg:+.1f}deg": bad_ncc,
        "estimated_relative_gains": {n: g.round(3).tolist() for n, g in zip(names, np.mean(rel, axis=0))},
        "setup_seconds": stitcher.setup_seconds,
        "stitch_ms_mean": 1000 * float(np.mean(times[1:] if len(times) > 1 else times)),
    }
    bev_info = dataset.metadata.get("bev_reference")
    if bev_info:
        bev = BevCamera(bev_info["size"], bev_info["fov_deg"], bev_info["height_m"])
        results = [bev_comparison(dataset, stitcher, f, bev) for f in range(dataset.num_frames)]
        results = [r[0] for r in results if r is not None]
        metrics["bev_gradient_ncc"] = float(np.mean([r["gradient_ncc"] for r in results]))
        metrics["bev_mean_abs_error"] = float(np.mean([r["mean_abs_error"] for r in results]))

    truth = expected_compensation(dataset)
    if truth is not None:
        metrics["true_relative_gains"] = {n: g.round(3).tolist() for n, g in zip(names, truth)}
        metrics["gain_abs_error_mean"] = float(np.abs(np.mean(rel, axis=0) - truth).mean())
    return metrics


def main():
    """
    Command-line entry point: print and optionally save the metrics.

    Inputs:  none (command-line arguments).
    Outputs: none.
    """
    parser = argparse.ArgumentParser(description="Evaluate the surround-view bowl pipeline.")
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--perturb-camera", default="left")
    parser.add_argument("--perturb-deg", type=float, default=1.0)
    parser.add_argument("--out", type=Path, help="optional JSON output path")
    args = parser.parse_args()

    metrics = evaluate(SurroundDataset(args.dataset), load_config(args.config),
                       args.perturb_camera, args.perturb_deg)
    text = json.dumps(metrics, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
