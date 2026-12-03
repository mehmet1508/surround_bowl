"""
conftest.py
===========

Shared pytest fixtures.

``mini_rig`` is a tiny pre-rendered surround-view dataset stored in
tests/fixtures/mini_rig (four 320x240 fisheye frames of a parking-lot scene,
ego masks and exact calibration). The cameras deliberately have strong
exposure differences, recorded in the calibration metadata as
"ground_truth_exposure_gains", so photometric compensation can be checked.
"""

from pathlib import Path

import pytest

from surround_bowl.dataset import SurroundDataset

MINI_RIG_DIR = Path(__file__).resolve().parent / "fixtures" / "mini_rig"


@pytest.fixture(scope="session")
def mini_rig() -> SurroundDataset:
    """
    Load the test fixture dataset once per test session.

    Inputs:  none.
    Outputs: SurroundDataset of tests/fixtures/mini_rig.
    """
    return SurroundDataset(MINI_RIG_DIR)
