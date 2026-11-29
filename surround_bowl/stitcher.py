"""
stitcher.py
===========

Orchestrates the bowl method: turns four camera images into one bowl texture.

Initialisation (once per rig + bowl configuration):
    1. sample the bowl surface into a dense texel grid      (bowl.py)
    2. project every texel into every camera -> LUTs        (projection_lut.py)
    3. derive normalised blend weights                       (blending.py)
    4. pre-select floor overlap samples for gain estimation  (photometric.py)

Per frame:
    1. remap each camera image onto the texture via its LUT
    2. estimate per-camera RGB gains from the overlaps (optional)
    3. accumulate sum_i w_i * g_i * image_i
    4. paint texels seen by no camera (under the vehicle) with a fill colour
"""

import time
from dataclasses import dataclass

import numpy as np

from surround_bowl.blending import compute_blend_weights, texture_feathers, weight_visualisation
from surround_bowl.bowl import BowlSurface
from surround_bowl.config import AppConfig
from surround_bowl.photometric import GainCompensator
from surround_bowl.projection_lut import build_luts

# Debug colours (RGB) per camera, used by the blend visualisation.
CAMERA_COLORS = np.array([[230, 60, 60], [60, 120, 230], [60, 200, 90], [240, 200, 40]])

# Colour of bowl texels that no camera can see (the area under the vehicle).
UNSEEN_COLOR = np.array([40, 40, 44], dtype=np.float32)


def support_column_ranges(weight: np.ndarray) -> list:
    """
    Contiguous texture column ranges in which a camera has non-zero weight.

    Each camera covers only an azimuth sector of the bowl (about a third of
    the texture), so restricting the per-frame accumulation to these ranges
    saves most of the arithmetic. The front camera straddles u = 0 and
    therefore yields two ranges.

    Inputs:  weight - (H, W) blend weight of one camera.
    Outputs: list of (start, stop) column index pairs.
    """
    used = np.concatenate([[False], weight.max(axis=0) > 0, [False]])
    edges = np.flatnonzero(np.diff(used.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[0::2], edges[1::2])]


@dataclass
class StitchResult:
    """
    Output of one stitching call.

    Attributes:
        texture - (H, W, 3) uint8 bowl texture (row 0 = bowl centre).
        gains   - (N, 3) RGB gains that were applied.
        warped  - list of N (H, W, 3) uint8 per-camera resampled images.
        seconds - wall-clock time of the call.
    """

    texture: np.ndarray
    gains: np.ndarray
    warped: list
    seconds: float


class SurroundViewStitcher:
    """
    Pre-computes the bowl LUTs/weights for a rig and stitches frames.

    Public attributes:
        cameras  - list of FisheyeCamera.
        bowl     - BowlSurface.
        weights  - (N, H, W) float32 normalised blend weights.
        coverage - (H, W) bool, texel seen by at least one camera.
        gain_compensator - GainCompensator.
        setup_seconds    - time spent in the one-off pre-computation.
    """

    def __init__(self, cameras: list, ego_masks: dict, config: AppConfig):
        """
        Run the one-off pre-computation for a rig and configuration.

        Inputs:  cameras   - list of calibrated FisheyeCamera.
                 ego_masks - dict camera name -> (h, w) bool ego-vehicle mask.
                 config    - AppConfig (bowl, blend and texture parameters).
        Outputs: none.
        """
        start = time.perf_counter()
        self.cameras = cameras
        self.config = config
        tex = config.texture

        # BowlSurface(params) -> parametric bowl; texel_grid -> (H, W, 3) points.
        self.bowl = BowlSurface(config.bowl)
        texel_points = self.bowl.texel_grid(tex.width, tex.height)

        # build_luts(cameras, points) -> one CameraLUT per camera.
        self.luts = build_luts(cameras, texel_points)
        del texel_points  # ~100 MB of float64 no longer needed

        # texture_feathers(...) -> (N, H, W) border feathers on the bowl;
        # compute_blend_weights(...) -> normalised weights and coverage mask.
        feathers = texture_feathers(cameras, self.luts, ego_masks, config.blend.feather_px)
        self.weights, self.coverage = compute_blend_weights(self.luts, feathers, config.blend.sharpness)
        self._supports = [support_column_ranges(w) for w in self.weights]

        # GainCompensator(seen, ground rows, prior) pre-selects floor overlap
        # texels lying well inside both cameras' usable regions.
        self.gain_compensator = GainCompensator(
            feathers > 0.5, self.bowl.ground_texel_mask(tex.height), config.blend.gain_prior)
        self.setup_seconds = time.perf_counter() - start

    def warp(self, images: dict) -> list:
        """
        Resample each camera image onto the bowl texture.

        Inputs:  images - dict camera name -> (h, w, 3) uint8 RGB image.
        Outputs: list of N (H, W, 3) uint8 images in texture space.
        """
        # CameraLUT.sample(image) -> image remapped through the LUT.
        return [lut.sample(images[cam.name]) for cam, lut in zip(self.cameras, self.luts)]

    def stitch(self, images: dict, photometric: bool = None) -> StitchResult:
        """
        Produce the blended bowl texture for one synchronised frame.

        Inputs:  images      - dict camera name -> (h, w, 3) uint8 RGB image.
                 photometric - override config.blend.photometric (None = use
                               configuration).
        Outputs: StitchResult.
        """
        start = time.perf_counter()
        use_gains = self.config.blend.photometric if photometric is None else photometric
        warped = self.warp(images)
        # GainCompensator.estimate(warped) -> (N, 3) RGB gains.
        gains = self.gain_compensator.estimate(warped) if use_gains else np.ones((len(warped), 3))

        accum = np.zeros(warped[0].shape, dtype=np.float32)
        for image, weight, gain, ranges in zip(warped, self.weights, gains, self._supports):
            gain = gain.astype(np.float32)
            for c0, c1 in ranges:
                # Fold the scalar weight and the RGB gain into one multiplier.
                accum[:, c0:c1] += image[:, c0:c1] * (weight[:, c0:c1, None] * gain)
        accum[~self.coverage] = UNSEEN_COLOR
        texture = np.clip(accum + 0.5, 0, 255).astype(np.uint8)
        return StitchResult(texture, gains, warped, time.perf_counter() - start)

    def blend_visualisation(self) -> np.ndarray:
        """
        Texture colour-coding each camera's blend weight.

        Inputs:  none.
        Outputs: (H, W, 3) uint8 debug texture.
        """
        # weight_visualisation(weights, colors) -> weighted colour mix.
        image = weight_visualisation(self.weights, CAMERA_COLORS[: len(self.cameras)])
        image[~self.coverage] = UNSEEN_COLOR.astype(np.uint8)
        return image
