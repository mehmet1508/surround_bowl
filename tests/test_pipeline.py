"""
test_pipeline.py
================

Integration tests: blending, photometric compensation and the full stitcher
on the small pre-rendered fixture dataset (see conftest.py).
"""

import numpy as np
import pytest

from surround_bowl.blending import feather_map
from surround_bowl.config import AppConfig, TextureParams
from surround_bowl.photometric import GainCompensator, overlap_error
from surround_bowl.stitcher import SurroundViewStitcher, support_column_ranges


@pytest.fixture(scope="module")
def small_frame(mini_rig):
    """
    The fixture frame: four 320x240 images with strong exposure differences.

    Inputs:  mini_rig - SurroundDataset fixture (conftest.py).
    Outputs: (cameras, images dict, masks dict).
    """
    # SurroundDataset.load_frame(i) -> {camera name: RGB image}.
    return mini_rig.cameras, mini_rig.load_frame(0), mini_rig.masks


@pytest.fixture(scope="module")
def stitcher(small_frame):
    """
    Stitcher with a reduced texture size.

    Inputs:  small_frame - fixture.
    Outputs: SurroundViewStitcher.
    """
    cameras, _, masks = small_frame
    config = AppConfig(texture=TextureParams(width=1024, height=256, mesh_u=64, mesh_v=32))
    config.blend.feather_px = 10.0
    return SurroundViewStitcher(cameras, masks, config)


def test_feather_map_ramps_from_border():
    """
    Feather is 0 on the border, 1 deep inside, and monotone in between.

    Inputs:  none.
    Outputs: none (assertions).
    """
    usable = np.ones((50, 50), dtype=bool)
    feather = feather_map(usable, 10.0)
    assert feather[0, 25] < 0.05 and feather[25, 25] == 1.0
    assert np.all(np.diff(feather[:25, 25]) >= 0)


def test_support_column_ranges_handles_wraparound():
    """
    A weight band crossing u = 0 is split into two ranges.

    Inputs:  none.
    Outputs: none (assertions).
    """
    weight = np.zeros((2, 10))
    weight[:, [0, 1, 8, 9]] = 1.0
    assert support_column_ranges(weight) == [(0, 2), (8, 10)]


def test_weights_partition_of_unity(stitcher):
    """
    Weights sum to 1 where covered, the area under the car is uncovered,
    and the four overlap pairs (front/rear x left/right) are detected.

    Inputs:  stitcher - fixture.
    Outputs: none (assertions).
    """
    total = stitcher.weights.sum(axis=0)
    assert np.allclose(total[stitcher.coverage], 1.0, atol=1e-5)
    assert not stitcher.coverage[0].any()       # bowl centre = under the car
    # Everything farther than 3.5 m (outside the car footprint) is seen.
    height = stitcher.coverage.shape[0]
    radius = stitcher.bowl.radius_from_v((np.arange(height) + 0.5) / height)
    assert stitcher.coverage[radius > 3.5].all()
    assert len(stitcher.gain_compensator.pairs) == 4


def test_gain_compensation_recovers_exposure(mini_rig, small_frame, stitcher):
    """
    Estimated relative gains invert the simulated exposure differences and
    reduce the photometric seam error.

    Inputs:  mini_rig, small_frame, stitcher - fixtures.
    Outputs: none (assertions).
    """
    _, images, _ = small_frame
    result = stitcher.stitch(images, photometric=True)
    names = [cam.name for cam in stitcher.cameras]
    truth = mini_rig.metadata["ground_truth_exposure_gains"]
    applied = np.array([truth[n] for n in names]) ** (1 / 2.2)   # gamma space
    recovered = result.gains / result.gains[0]
    expected = applied[0] / applied
    np.testing.assert_allclose(recovered, expected, rtol=0.06)

    pairs = stitcher.gain_compensator.pairs
    assert overlap_error(result.warped, pairs, result.gains) < 0.6 * overlap_error(result.warped, pairs)


def test_gain_compensator_without_overlap_returns_identity():
    """
    No overlapping texels -> gains of exactly one.

    Inputs:  none.
    Outputs: none (assertions).
    """
    seen = np.zeros((2, 8, 8), dtype=bool)
    seen[0, :, :4] = True
    seen[1, :, 4:] = True
    comp = GainCompensator(seen, np.ones(8, dtype=bool), prior=0.1)
    warped = [np.full((8, 8, 3), 100, np.uint8), np.full((8, 8, 3), 50, np.uint8)]
    assert np.all(comp.estimate(warped) == 1.0)


def test_stitched_texture_is_consistent_with_cameras(small_frame, stitcher):
    """
    On the floor, the stitched texture equals the dominant camera's
    (gain-corrected) sample up to blending, noise and gain residuals.

    Inputs:  small_frame, stitcher - fixtures.
    Outputs: none (assertions).
    """
    _, images, _ = small_frame
    result = stitcher.stitch(images)
    floor = stitcher.bowl.ground_texel_mask(stitcher.weights.shape[1])
    dominant = np.argmax(stitcher.weights, axis=0)
    strong = (stitcher.weights.max(axis=0) > 0.95) & floor[:, None] & stitcher.coverage
    reference = np.zeros_like(result.texture, dtype=np.float64)
    for i, (warped, gain) in enumerate(zip(result.warped, result.gains)):
        sel = strong & (dominant == i)
        reference[sel] = warped[sel] * gain
    diff = np.abs(result.texture[strong].astype(np.float64) - reference[strong])
    assert diff.mean() < 2.0


def test_extreme_sharpness_does_not_lose_coverage(small_frame, stitcher):
    """
    Regression: with a very large sharpness exponent the raw weights of all
    cameras underflow in overlaps; coverage must still match the soft setting.

    Inputs:  small_frame, stitcher - fixtures.
    Outputs: none (assertions).
    """
    cameras, _, masks = small_frame
    config = AppConfig(texture=TextureParams(width=1024, height=256, mesh_u=64, mesh_v=32))
    config.blend.feather_px = 10.0
    config.blend.sharpness = 64.0
    sharp = SurroundViewStitcher(cameras, masks, config)
    np.testing.assert_array_equal(sharp.coverage, stitcher.coverage)
    assert np.allclose(sharp.weights.sum(axis=0)[sharp.coverage], 1.0, atol=1e-5)
    assert np.isfinite(sharp.weights).all()


def test_dataset_reads_jpeg_frames(tmp_path, mini_rig):
    """
    Frames stored as JPEG are indexed and loaded like PNG frames.

    Inputs:  tmp_path - pytest temporary directory; mini_rig - fixture.
    Outputs: none (assertions).
    """
    import shutil

    import cv2

    from surround_bowl.dataset import SurroundDataset

    shutil.copy(mini_rig.root / "calibration.json", tmp_path / "calibration.json")
    for cam in mini_rig.cameras:
        folder = tmp_path / "frames" / cam.name
        folder.mkdir(parents=True)
        image = cv2.imread(str(mini_rig.root / "frames" / cam.name / "000000.png"))
        cv2.imwrite(str(folder / "000000.jpg"), image)
    dataset = SurroundDataset(tmp_path)
    assert dataset.num_frames == 1
    assert dataset.load_frame(0)["front"].shape == (240, 320, 3)
