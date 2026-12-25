"""Kernel functions for functional output regression.

This module provides kernel implementations for use in Gaussian Processes
and kernel methods.
"""

from foreg.kernel.gaussian import Gaussian
from foreg.kernel.laplacian import Laplacian

__all__ = [
    "Gaussian",
    "Laplacian",
]
