"""Datasets and data corruption utilities."""

from foreg.dataset.outliers import (
    add_type1_outliers,
    add_type2_outliers,
    add_type3_outliers,
)
from foreg.dataset.synthetic import SyntheticGPMixture

__all__ = [
    "SyntheticGPMixture",
    "add_type1_outliers",
    "add_type2_outliers",
    "add_type3_outliers",
]
