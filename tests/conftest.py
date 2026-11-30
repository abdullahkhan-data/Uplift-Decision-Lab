"""Shared fixtures."""

from __future__ import annotations

import os

# Small test problems run faster (and deterministically) with few native threads.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pytest
from hypothesis import settings

from uplift_lab.data import UpliftDataset, make_synthetic

settings.register_profile("ci", max_examples=60, deadline=None)
settings.register_profile("dev", max_examples=30, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


@pytest.fixture(scope="session")
def continuous_data() -> UpliftDataset:
    """Two-treatment RCT with a continuous outcome and a strong effect signal."""
    return make_synthetic(12000, outcome="continuous", seed=11)


@pytest.fixture(scope="session")
def revenue_data() -> UpliftDataset:
    """Two-treatment RCT with conversion and spend outcomes, like Hillstrom."""
    return make_synthetic(6000, outcome="revenue", seed=12)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)
