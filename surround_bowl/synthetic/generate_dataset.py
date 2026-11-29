"""
generate_dataset.py
===================

Command-line tool that renders a synthetic surround-view dataset.

For every frame the ego vehicle drives forward by ``--step`` metres and each
of the four fisheye cameras is ray traced through the exact Kannala-Brandt
model of rig.py (with supersampling for anti-aliasing). A simple camera
imaging pipeline then adds what real surround-view rigs suffer from:

    * a different auto-exposure / white-balance gain per camera,
    * lens vignetting (darkening towards the fisheye border),
    * sensor noise and gamma encoding.

Output layout (consumed by surround_bowl.dataset.SurroundDataset)::

    <out>/calibration.json          exact intrinsics + extrinsics
    <out>/masks/<camera>.png        ego-vehicle masks (255 = scene)
    <out>/frames/<camera>/<idx>.png 8-bit RGB images

Usage:
    python -m surround_bowl.synthetic.generate_dataset --out data/synthetic --frames 8
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from surround_bowl.dataset import save_calibration
from surround_bowl.synthetic.rig import EGO_BOX_HI, EGO_BOX_LO, default_rig
from surround_bowl.synthetic.scene import build_parking_lot

# Per-camera RGB gains simulating independent auto-exposure / white balance.
EXPOSURE_GAINS = {
    "front": (1.00, 1.00, 1.00),
    "rear": (0.78, 0.80, 0.86),
    "left": (1.20, 1.12, 1.02),
    "right": (0.90, 0.96, 1.04),
}
VIGNETTE_STRENGTH = 0.30   # relative darkening at the FOV border
NOISE_SIGMA = 1.5          # sensor noise, 8-bit units
GAMMA = 2.2


def render_camera(camera, ego_offset: np.ndarray, supersample: int, rows_per_chunk: int = 24):
    """
    Ray trace one camera image in linear light.

    Inputs:  camera         - FisheyeCamera (vehicle-frame calibration).
             ego_offset     - (3,) ego-vehicle translation in the world (m).
             supersample    - samples per pixel along each axis.
             rows_per_chunk - image rows traced per batch (bounds memory).
    Outputs: (radiance, ego_fraction)
             radiance     - (H, W, 3) float32 linear RGB, black outside FOV.
             ego_fraction - (H, W) float32 fraction of samples on the ego car.
    """
    # build_parking_lot(lo, hi) -> Scene with the ego body at the given place.
    scene = build_parking_lot(EGO_BOX_LO + ego_offset, EGO_BOX_HI + ego_offset)
    s = supersample
    radiance = np.zeros((camera.height, camera.width, 3), dtype=np.float32)
    ego_fraction = np.zeros((camera.height, camera.width), dtype=np.float32)
    sub = (np.arange(s) + 0.5) / s - 0.5   # sub-pixel offsets around centres
    origin = camera.position + ego_offset

    for row0 in range(0, camera.height, rows_per_chunk):
        rows = np.arange(row0, min(row0 + rows_per_chunk, camera.height))
        # Sample grid of shape (rows, s, width, s) -> flattened rays.
        v = (rows[:, None, None, None] + sub[None, :, None, None])
        u = (np.arange(camera.width)[None, None, :, None] + sub[None, None, None, :])
        v, u = np.broadcast_arrays(v, u)
        uv = np.stack([u.ravel(), v.ravel()], axis=1)

        # FisheyeCamera.unproject(uv) -> unit world rays; pixel_theta -> angles.
        dirs = camera.unproject(uv)
        inside = camera.pixel_theta(uv) <= camera.theta_max
        origins = np.broadcast_to(origin, dirs.shape)

        rgb = np.zeros((uv.shape[0], 3), dtype=np.float32)
        ego = np.zeros(uv.shape[0], dtype=np.float32)
        # Scene.trace(origins, dirs) -> (linear radiance, object id per ray).
        traced, ids = scene.trace(origins[inside], dirs[inside])
        rgb[inside] = traced
        ego[inside] = np.isin(ids, list(scene.ego_ids))

        shape = (rows.size, s, camera.width, s)
        radiance[rows] = rgb.reshape(*shape, 3).mean(axis=(1, 3))
        ego_fraction[rows] = ego.reshape(shape).mean(axis=(1, 3))
    return radiance, ego_fraction


def apply_imaging_pipeline(radiance: np.ndarray, camera, gains, rng: np.random.Generator,
                           ideal: bool) -> np.ndarray:
    """
    Convert linear radiance into an 8-bit camera image.

    Inputs:  radiance - (H, W, 3) linear RGB.
             camera   - FisheyeCamera (for the vignetting radius).
             gains    - (3,) RGB exposure / white-balance gains.
             rng      - random generator for sensor noise.
             ideal    - if True skip gains, vignetting and noise.
    Outputs: (H, W, 3) uint8 RGB image.
    """
    image = radiance.copy()
    if not ideal:
        v, u = np.mgrid[0:camera.height, 0:camera.width]
        uv = np.stack([u.ravel(), v.ravel()], axis=1).astype(np.float64)
        ratio = (camera.pixel_theta(uv) / camera.theta_max).reshape(camera.height, camera.width)
        vignette = 1.0 - VIGNETTE_STRENGTH * np.clip(ratio, 0, 1) ** 4
        image *= (vignette[..., None] * np.asarray(gains, dtype=np.float32))
    encoded = 255.0 * np.clip(image, 0.0, 1.0) ** (1.0 / GAMMA)
    if not ideal:
        encoded += rng.normal(0.0, NOISE_SIGMA, encoded.shape)
    return np.clip(encoded + 0.5, 0, 255).astype(np.uint8)


def ego_mask_from_fraction(ego_fraction: np.ndarray, margin_px: int = 3) -> np.ndarray:
    """
    Conservative ego-vehicle mask.

    Inputs:  ego_fraction - (H, W) fraction of samples hitting the ego body.
             margin_px    - safety dilation of the car region in pixels.
    Outputs: (H, W) uint8 mask, 255 = scene pixel, 0 = ego vehicle.
    """
    ego = (ego_fraction > 0.0).astype(np.uint8)
    kernel = np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8)
    # cv2.dilate(mask, kernel) grows the ego region by margin_px pixels.
    ego = cv2.dilate(ego, kernel)
    return np.where(ego > 0, 0, 255).astype(np.uint8)


def _render_job(job):
    """
    Worker entry point (top-level so it can be pickled).

    Inputs:  job - (camera, ego_offset, supersample) tuple.
    Outputs: result of render_camera.
    """
    camera, ego_offset, supersample = job
    return render_camera(camera, ego_offset, supersample)


def write_rgb(path: Path, image: np.ndarray) -> None:
    """
    Save an RGB image as PNG.

    Inputs:  path - destination; image - (H, W, 3) uint8 RGB.
    Outputs: none.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite expects BGR channel order.
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def parse_args():
    """
    Parse command-line arguments.

    Inputs:  none (reads sys.argv).
    Outputs: argparse.Namespace.
    """
    parser = argparse.ArgumentParser(description="Render a synthetic 4-camera fisheye dataset.")
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--supersample", type=int, default=2, help="samples per pixel per axis")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--step", type=float, default=0.5, help="forward motion per frame (m)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ideal", action="store_true",
                        help="disable exposure differences, vignetting and noise")
    return parser.parse_args()


def main():
    """
    Render all frames and write the dataset to disk.

    Inputs:  none (command-line arguments).
    Outputs: none.
    """
    args = parse_args()
    cameras = default_rig(args.width, args.height)
    rng = np.random.default_rng(args.seed)
    start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for frame in range(args.frames):
            offset = np.array([frame * args.step, 0.0, 0.0])
            jobs = [(cam, offset, args.supersample) for cam in cameras]
            for cam, (radiance, ego_fraction) in zip(cameras, pool.map(_render_job, jobs)):
                image = apply_imaging_pipeline(radiance, cam, EXPOSURE_GAINS[cam.name], rng, args.ideal)
                write_rgb(args.out / "frames" / cam.name / f"{frame:06d}.png", image)
                if frame == 0:
                    # The ego body is rigid w.r.t. the cameras: one mask suffices.
                    mask_path = args.out / "masks" / f"{cam.name}.png"
                    mask_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(mask_path), ego_mask_from_fraction(ego_fraction))
            print(f"frame {frame + 1}/{args.frames} done ({time.perf_counter() - start:.1f} s)")

    save_calibration(args.out / "calibration.json", cameras, metadata={
        "source": "surround_bowl.synthetic (ray traced)",
        "ego_box": {"lo": EGO_BOX_LO.tolist(), "hi": EGO_BOX_HI.tolist()},
        "ground_truth_exposure_gains": {} if args.ideal else EXPOSURE_GAINS,
        "frame_step_m": args.step,
        "supersample": args.supersample,
    })
    print(f"Dataset written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
