"""
dataset.py
==========

Loading of a surround-view dataset from disk.

Expected directory layout (used by the shared data archive and easy to
reproduce for real rigs)::

    <dataset>/
        calibration.json            rig calibration (see camera_model.py)
        masks/<camera>.png          optional ego-vehicle masks
                                    (255 = scene pixel, 0 = own car body)
        frames/<camera>/<idx>.png   synchronised images, one folder per camera
        reference/<kind>/<idx>.png  optional per-frame references (e.g. "bev")

Frame and reference images may be PNG or JPEG (.png, .jpg, .jpeg).

Images are returned as RGB uint8 arrays; masks as boolean arrays.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from surround_bowl.camera_model import FisheyeCamera, camera_from_dict

# Canonical camera order used throughout the project.
CAMERA_ORDER = ("front", "rear", "left", "right")

# Accepted image file extensions for frames and references.
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def find_image(folder: Path, stem: str):
    """
    Image file with a given stem in any accepted format.

    Inputs:  folder - directory to look in; stem - file name without suffix.
    Outputs: Path of the first existing candidate, or None.
    """
    for suffix in IMAGE_SUFFIXES:
        candidate = folder / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def load_calibration(path: Path) -> list:
    """
    Read a rig calibration file.

    Inputs:  path - path to calibration.json.
    Outputs: (cameras, metadata)
             cameras  - list of FisheyeCamera sorted in CAMERA_ORDER (unknown
                        camera names are appended afterwards in file order).
             metadata - free-form dictionary (empty if absent).
    """
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    # camera_from_dict(entry) -> camera object of the model named in the file.
    cameras = [camera_from_dict(entry) for entry in data["cameras"]]
    rank = {name: i for i, name in enumerate(CAMERA_ORDER)}
    return sorted(cameras, key=lambda cam: rank.get(cam.name, len(rank))), data.get("metadata", {})


def save_calibration(path: Path, cameras: list, metadata: dict = None) -> None:
    """
    Write a rig calibration file.

    Inputs:  path     - destination calibration.json.
             cameras  - list of FisheyeCamera.
             metadata - optional free-form dictionary stored alongside.
    Outputs: none (file written).
    """
    payload = {"frame_convention": "x forward, y left, z up; camera: OpenCV",
               "cameras": [cam.to_dict() for cam in cameras]}
    if metadata:
        payload["metadata"] = metadata
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def read_rgb(path: Path) -> np.ndarray:
    """
    Read an image file as RGB.

    Inputs:  path - image path.
    Outputs: (H, W, 3) uint8 RGB array.
    """
    # cv2.imread(path) -> BGR uint8 array or None if the file is unreadable.
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    # cv2.cvtColor converts the channel order BGR -> RGB.
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class SurroundDataset:
    """
    A synchronised four-camera dataset with calibration and ego masks.

    Public attributes:
        root      - dataset directory.
        cameras   - list of FisheyeCamera (CAMERA_ORDER).
        metadata  - free-form calibration metadata (e.g. ego-vehicle box).
        masks     - dict camera name -> (H, W) bool mask (True = usable pixel).
        num_frames- number of synchronised frames.
    """

    def __init__(self, root):
        """
        Index a dataset directory.

        Inputs:  root - path to the dataset directory.
        Outputs: none.
        """
        self.root = Path(root)
        # load_calibration(path) -> (list of FisheyeCamera, metadata dict).
        self.cameras, self.metadata = load_calibration(self.root / "calibration.json")
        self.masks = {cam.name: self._load_mask(cam) for cam in self.cameras}
        self._frame_files = self._index_frames()
        self.num_frames = len(self._frame_files)
        if self.num_frames == 0:
            raise FileNotFoundError(f"No complete frames found under {self.root / 'frames'}")

    def _load_mask(self, camera: FisheyeCamera) -> np.ndarray:
        """
        Load the ego-vehicle mask of one camera, or an all-valid mask.

        Inputs:  camera - FisheyeCamera whose mask is requested.
        Outputs: (H, W) bool array, True where the scene is visible.
        """
        path = self.root / "masks" / f"{camera.name}.png"
        if not path.exists():
            return np.ones((camera.height, camera.width), dtype=bool)
        # cv2.imread(..., IMREAD_GRAYSCALE) -> (H, W) uint8 array.
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        return mask > 127

    def _index_frames(self) -> list:
        """
        Find frame indices for which every camera has an image.

        Inputs:  none.
        Outputs: sorted list of dicts camera name -> image path.
        """
        per_camera = {}
        for cam in self.cameras:
            folder = self.root / "frames" / cam.name
            files = folder.glob("*") if folder.exists() else []
            per_camera[cam.name] = {p.stem: p for p in files if p.suffix.lower() in IMAGE_SUFFIXES}
        common = set.intersection(*(set(files) for files in per_camera.values()))
        self._stems = sorted(common)
        return [{name: per_camera[name][stem] for name in per_camera} for stem in self._stems]

    def load_reference(self, index: int, kind: str, grayscale: bool = False):
        """
        Load an optional reference image belonging to a frame.

        Inputs:  index     - frame index.
                 kind      - reference folder name (e.g. "bev", "bev_labels").
                 grayscale - read single-channel data (labels) unchanged.
        Outputs: image array, or None if the dataset has no such reference.
        """
        path = find_image(self.root / "reference" / kind, self._stems[index % self.num_frames])
        if path is None:
            return None
        if grayscale:
            # cv2.imread(..., IMREAD_UNCHANGED) keeps raw single-channel ids.
            return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        return read_rgb(path)

    def load_frame(self, index: int) -> dict:
        """
        Load one synchronised frame.

        Inputs:  index - frame index in [0, num_frames).
        Outputs: dict camera name -> (H, W, 3) uint8 RGB image.
        """
        files = self._frame_files[index % self.num_frames]
        return {name: read_rgb(path) for name, path in files.items()}
