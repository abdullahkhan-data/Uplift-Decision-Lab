"""Data loaders: the Hillstrom e-mail experiment and a synthetic generator."""

from uplift_lab.data.dataset import UpliftDataset
from uplift_lab.data.hillstrom import (
    HILLSTROM_ARMS,
    HILLSTROM_SHA256,
    HILLSTROM_URL,
    fetch_hillstrom,
    load_hillstrom,
    prepare_hillstrom,
)
from uplift_lab.data.synthetic import make_synthetic

__all__ = [
    "HILLSTROM_ARMS",
    "HILLSTROM_SHA256",
    "HILLSTROM_URL",
    "UpliftDataset",
    "fetch_hillstrom",
    "load_hillstrom",
    "make_synthetic",
    "prepare_hillstrom",
]
