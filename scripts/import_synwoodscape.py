"""
import_synwoodscape.py
======================

Convert the SynWoodScape subset fetched by ``fetch_synwoodscape.py`` into the
project's dataset layout (see surround_bowl/dataset.py), and verify the
calibration against the bird's-eye-view (BEV) reference.

Steps:
    1. read the four calibration files (with the documented convention fixes);
    2. build ego-vehicle masks from the semantic labels (class 24);
    3. measure, per camera, how well its lane markings land on the BEV lane
       markings (chamfer distance in BEV pixels) for the stored calibration
       and for the corrected one; optionally refine further (--refine);
    4. write calibration.json, masks/, frames/ and reference/ (BEV images and
       labels). Images are hard-linked, so no extra disk space is used.

Usage:
    python scripts/import_synwoodscape.py --raw data/synwoodscape_raw --out data/synwoodscape [--refine]
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surround_bowl.bev import BevCamera  # noqa: E402
from surround_bowl.dataset import save_calibration  # noqa: E402
from surround_bowl.extrinsic_refinement import (  # noqa: E402
    LaneObservation, bev_distance_map, chamfer_cost, lane_pixels, refine_extrinsics)
from surround_bowl.geometry import mount_angles_from_rotation  # noqa: E402
from surround_bowl.synwoodscape import (  # noqa: E402
    CAMERA_NAMES, CLASS_ROAD_LINE, ego_mask_from_labels, load_camera)

CLIP_PX = 40.0          # truncation of the chamfer cost (BEV pixels)
MAX_THETA_DEG = 80.0    # only use lane pixels in the well-resolved lens centre
MAX_POINTS = 3000       # lane pixels per frame and camera


def link_or_copy(source: Path, destination: Path) -> None:
    """
    Hard-link a file (no extra disk space), copying if linking fails.

    Inputs:  source, destination - file paths.
    Outputs: none.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def read_labels(path: Path) -> np.ndarray:
    """
    Read a semantic class-id image.

    Inputs:  path - PNG with one class id per pixel.
    Outputs: (H, W) uint8 array.
    """
    # cv2.imread(..., IMREAD_UNCHANGED) keeps the raw single-channel ids.
    labels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if labels is None:
        raise FileNotFoundError(path)
    return labels if labels.ndim == 2 else labels[..., 0]


def sample_ids(raw: Path) -> list:
    """
    Sample indices for which all four fisheye images and the BEV exist.

    Inputs:  raw - raw SynWoodScape folder.
    Outputs: sorted list of id strings (e.g. "00025").
    """
    ids = None
    for camera_id in list(CAMERA_NAMES) + ["BEV"]:
        found = {p.stem.rsplit("_", 1)[0] for p in (raw / "rgb_images").glob(f"*_{camera_id}.png")}
        ids = found if ids is None else ids & found
    return sorted(ids)


def lane_observations(camera, camera_id: str, raw: Path, ids: list, bev_distances: dict,
                      rng: np.random.Generator) -> list:
    """
    Collect lane-line evidence of one camera over all samples.

    Inputs:  camera        - camera object (provides the lens model).
             camera_id     - SynWoodScape id (FV, RV, MVL, MVR).
             raw           - raw folder; ids - sample ids.
             bev_distances - dict id -> BEV distance map.
             rng           - random generator for subsampling.
    Outputs: list of LaneObservation.
    """
    observations = []
    for sample in ids:
        labels = read_labels(raw / "semantic_annotations" / "gtLabels" / f"{sample}_{camera_id}.png")
        # lane_pixels(...) -> (N, 2) road-line pixels inside the central cone.
        pixels = lane_pixels(camera, labels, CLASS_ROAD_LINE, MAX_THETA_DEG, MAX_POINTS, rng)
        observations.append(LaneObservation(pixels, bev_distances[sample]))
    return observations


def describe(camera) -> dict:
    """
    Human-readable pose summary for the report.

    Inputs:  camera - camera object.
    Outputs: dict with mount angles (deg) and position (m).
    """
    yaw, pitch, roll = mount_angles_from_rotation(camera.rotation)
    return {"yaw_pitch_roll_deg": [round(yaw, 2), round(pitch, 2), round(roll, 2)],
            "position_m": np.round(camera.position, 3).tolist()}


def main():
    """
    Run the conversion.

    Inputs:  none (command-line arguments).
    Outputs: none (files written, report printed).
    """
    parser = argparse.ArgumentParser(description="Convert SynWoodScape to the surround_bowl dataset format.")
    parser.add_argument("--raw", type=Path, default=Path("data/synwoodscape_raw"))
    parser.add_argument("--out", type=Path, default=Path("data/synwoodscape"))
    parser.add_argument("--refine", action="store_true",
                        help="fine-tune extrinsics against the BEV lane markings")
    args = parser.parse_args()

    ids = sample_ids(args.raw)
    bev = BevCamera()
    print(f"{len(ids)} complete samples")
    bev_distances = {s: bev_distance_map(read_labels(args.raw / "semantic_annotations" / "gtLabels" / f"{s}_BEV.png"),
                                         CLASS_ROAD_LINE, CLIP_PX) for s in ids}
    rng = np.random.default_rng(0)

    cameras, report = [], {}
    for camera_id, name in CAMERA_NAMES.items():
        calib_path = args.raw / "calibration_data" / f"{camera_id}.json"
        stored = load_camera(calib_path, fix_roll=False)
        corrected = load_camera(calib_path, fix_roll=True)
        observations = lane_observations(corrected, camera_id, args.raw, ids, bev_distances, rng)
        entry = {
            "chamfer_px_stored": round(chamfer_cost(stored, observations, bev, CLIP_PX), 3),
            "chamfer_px_corrected": round(chamfer_cost(corrected, observations, bev, CLIP_PX), 3),
            "corrected_pose": describe(corrected),
        }
        final = corrected
        if args.refine:
            # refine_extrinsics(...) -> (camera, cost before, cost after, d_rot deg, d_pos m)
            final, _, after, d_rot, d_pos = refine_extrinsics(corrected, observations, bev, CLIP_PX)
            entry.update({"chamfer_px_refined": round(after, 3), "refinement_rotation_deg": round(d_rot, 2),
                          "refinement_position_m": round(d_pos, 3), "refined_pose": describe(final)})
        report[name] = entry
        cameras.append(final)
        print(name, json.dumps(entry))

    # Ego masks and image links.
    for camera_id, name in CAMERA_NAMES.items():
        label_paths = [args.raw / "semantic_annotations" / "gtLabels" / f"{s}_{camera_id}.png" for s in ids]
        mask = ego_mask_from_labels([read_labels(p) for p in label_paths])
        (args.out / "masks").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out / "masks" / f"{name}.png"), mask)
        for sample in ids:
            link_or_copy(args.raw / "rgb_images" / f"{sample}_{camera_id}.png",
                         args.out / "frames" / name / f"{sample}.png")
    for sample in ids:
        link_or_copy(args.raw / "rgb_images" / f"{sample}_BEV.png", args.out / "reference" / "bev" / f"{sample}.png")
        link_or_copy(args.raw / "semantic_annotations" / "gtLabels" / f"{sample}_BEV.png",
                     args.out / "reference" / "bev_labels" / f"{sample}.png")

    save_calibration(args.out / "calibration.json", cameras, metadata={
        "source": "SynWoodScape V0.1.0 (CARLA), converted by scripts/import_synwoodscape.py",
        "calibration": "refined against BEV lane markings" if args.refine else "stored + convention fixes",
        "calibration_check": report,
        "bev_reference": {"size": bev.size, "fov_deg": bev.fov_deg, "height_m": bev.height_m,
                          "orientation": "image up = vehicle forward, image right = vehicle right"},
        "ego_box": {"lo": [-2.4, -0.95, 0.0], "hi": [2.4, 0.95, 1.5]},
    })
    print(f"Dataset written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
