"""Gaussian kernel implementation."""

from typing import Optional

import torch


class Gaussian:
    """Gaussian (Radial Basis Function) kernel.

    The Gaussian kernel is defined as:
        k(x, x') = exp(-gamma * ||x - x'||^2)

    where gamma is a positive parameter controlling the kernel width.
    Larger gamma values make the kernel more localized (narrower),
    while smaller gamma values make it broader.

    ``||x - x'||^2`` is the plain sum of squared differences over the
    features. For functions sampled at d locations, this is d times the
    Monte Carlo approximation of their squared L2 distance, so a kernel
    ``exp(-rho ||x - x'||_{L2}^2)`` corresponds to ``gamma = rho / d``.

    Args:
        gamma: Positive scalar controlling kernel width. Larger values
            produce more localized (less smooth) kernels.

    Example:
        >>> kernel = Gaussian(gamma=0.5)
        >>> x = torch.linspace(0, 1, 10)
        >>> K = kernel(x)  # Gram matrix (10, 10)
        >>>
        >>> # Cross-covariance
        >>> x1 = torch.linspace(0, 1, 5)
        >>> x2 = torch.linspace(0, 1, 8)
        >>> K_cross = kernel(x1, x2)  # Shape (5, 8)
        >>>
        >>> # Multidimensional inputs
        >>> x_2d = torch.randn(20, 3)  # 20 points in 3D
        >>> K_2d = kernel(x_2d)  # Shape (20, 20)
    """

    def __init__(self, gamma: float) -> None:
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        self.gamma = gamma

    def __call__(
        self,
        x1: torch.Tensor,
        x2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the Gaussian kernel matrix between inputs.

        Args:
            x1: Input tensor of shape (n1,) or (n1, d) where d is the
                feature dimension. For 1D inputs, will be reshaped to (n1, 1).
            x2: Optional second input tensor of shape (n2,) or (n2, d).
                If None, computes the Gram matrix K(x1, x1).

        Returns:
            Kernel matrix of shape (n1, n2) where:
                K[i, j] = exp(-gamma * ||x1[i] - x2[j]||^2)

        Example:
            >>> kernel = Gaussian(gamma=1.0)
            >>> x = torch.tensor([0.0, 0.5, 1.0])
            >>> K = kernel(x)
            >>> K.shape
            torch.Size([3, 3])
            >>> K[0, 0]  # Self-similarity is always 1
            tensor(1.)
        """
        # Handle self-covariance case
        if x2 is None:
            x2 = x1

        # Ensure inputs are 2D: (n_points, n_features)
        if x1.ndim == 1:
            x1 = x1.unsqueeze(-1)
        if x2.ndim == 1:
            x2 = x2.unsqueeze(-1)

        # Validate dimensions match
        if x1.shape[-1] != x2.shape[-1]:
            raise ValueError(
                f"Feature dimensions must match: x1 has {x1.shape[-1]} "
                f"features, x2 has {x2.shape[-1]} features"
            )

        # Compute pairwise squared Euclidean distances using matmuls
        # This is faster than torch.cdist
        # Formula: ||x1 - x2||^2 = ||x1||^2 + ||x2||^2 - 2*x1*x2^T
        x1_sq = (x1**2).sum(dim=-1, keepdim=True)
        x2_sq = (x2**2).sum(dim=-1, keepdim=True)
        sq_distances = x1_sq + x2_sq.T - 2 * x1 @ x2.T
        # Rounding can make the expansion slightly negative.
        sq_distances = sq_distances.clamp_min(0.0)

        # Apply Gaussian kernel: exp(-gamma * ||x1 - x2||^2)
        return torch.exp(-self.gamma * sq_distances)

    def __repr__(self) -> str:
        """String representation of the kernel."""
        return f"Gaussian(gamma={self.gamma})"
