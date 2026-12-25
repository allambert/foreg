"""Synthetic dataset generation for functional output regression.

This module provides tools for generating synthetic functional regression
datasets using Gaussian Process mixtures.
"""

from foreg.dataset.synthetic.gp_mixture import SyntheticGPMixture
from foreg.kernel.gaussian import Gaussian

__all__ = [
    "SyntheticGPMixture",
    "Gaussian",
]
