"""Synthetic dataset generation using Gaussian Process mixtures.

This module provides functionality to generate synthetic functional regression
datasets by mixing multiple Gaussian Process realizations.
"""

from types import NoneType
from typing import Optional, Tuple, cast

import torch

from foreg.kernel.gaussian import Gaussian


class SyntheticGPMixture:
    """Generate synthetic functional regression data using GP mixtures.

    This class generates pairs of input and output functions (X, Y) by:
    1. Drawing n_atoms Gaussian Process realizations for inputs
    2. Drawing n_atoms Gaussian Process realizations for outputs
    3. Creating random linear combinations using random coefficients

    The input and output GPs can have different gamma values and noise levels,
    allowing for flexible control over the smoothness and structure of the
    generated functions.

    Args:
        n_atoms: Number of GP atoms to use in the mixture. More atoms allow
            for more complex function representations.
        gamma_input: Gamma parameter(s) for input GP kernels. Larger values
            produce more localized (less smooth) kernels. Can be a single float
            (same for all atoms) or a list of floats (one per atom).
        gamma_output: Gamma parameter(s) for output GP kernels. Can be a single
            float (same for all atoms) or a list of floats (one per atom).
        noise_input: Optional noise standard deviation for the input GPs: its
            square is added to the diagonal of their covariances. Helps with
            numerical stability and adds observation noise.
        noise_output: Optional noise standard deviation for the output GPs.
        scale: Scaling factor for the random coefficients. Coefficients are
            drawn uniformly from [-scale/2, scale/2].
        device: Device to place tensors on ('cpu', 'cuda', 'mps', etc.)
        dtype: Data type for tensors (default: torch.float32)

    Example:
        >>> # Create generator with 4 atoms
        >>> generator = SyntheticGPMixture(
        ...     n_atoms=4,
        ...     gamma_input=[1.0, 2.0, 1.5, 2.5],
        ...     gamma_output=[1.0, 2.0, 1.5, 2.5],
        ...     noise_input=0.01,
        ...     noise_output=0.01,
        ...     scale=2.0,
        ...     device='cuda'
        ... )
        >>>
        >>> # Generate time points
        >>> t = torch.linspace(0, 1, 100, device='cuda')
        >>>
        >>> # Draw GP atoms
        >>> generator.draw_gp_atoms(t, seed=42)
        >>>
        >>> # Sample 50 function pairs
        >>> X, Y = generator.sample(n_samples=50, seed_coefficients=123)
    """

    def __init__(
        self,
        n_atoms: int,
        gamma_input: list[float],
        gamma_output: list[float],
        noise_input: Optional[float | list[float]] = None,
        noise_output: Optional[float | list[float]] = None,
        scale: float = 2.0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> None:
        self.n_atoms = n_atoms
        self.scale = scale
        self.device = torch.device(device)
        self.dtype = dtype

        self.gamma_input = gamma_input
        self.gamma_output = gamma_output

        # Validate gamma lists
        if len(self.gamma_input) != n_atoms:
            raise ValueError(
                f"gamma_input must have length {n_atoms}, "
                f"got {len(self.gamma_input)}"
            )
        if len(self.gamma_output) != n_atoms:
            raise ValueError(
                f"gamma_output must have length {n_atoms}, "
                f"got {len(self.gamma_output)}"
            )

        # Validate gamma values are positive
        for i, gamma in enumerate(self.gamma_input):
            if gamma <= 0:
                raise ValueError(
                    f"gamma_input[{i}] must be positive, got {gamma}"
                )
        for i, gamma in enumerate(self.gamma_output):
            if gamma <= 0:
                raise ValueError(
                    f"gamma_output[{i}] must be positive, got {gamma}"
                )

        # Handle noise: convert single values to lists
        if isinstance(noise_input, (float, NoneType)):
            self.noise_input: list[Optional[float]] = [noise_input] * n_atoms
        else:
            self.noise_input: list[Optional[float]] = cast(
                list[Optional[float]], noise_input
            )

        if isinstance(noise_output, (float, NoneType)):
            self.noise_output: list[Optional[float]] = [noise_output] * n_atoms
        else:
            self.noise_output: list[Optional[float]] = cast(
                list[Optional[float]], noise_output
            )

        # GP atoms will be stored here after drawing
        self.gp_input: Optional[torch.Tensor] = None
        self.gp_output: Optional[torch.Tensor] = None
        self.grid: Optional[torch.Tensor] = None

    def _sample_gp(
        self,
        grid: torch.Tensor,
        gamma: float,
        noise: Optional[float],
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Sample a single Gaussian Process realization.

        Args:
            grid: Time points of shape (n_points,)
            gamma: Gamma parameter for the Gaussian kernel
            noise: Optional noise standard deviation (its square is added
                to the diagonal of the covariance)
            generator: Random number generator for reproducibility

        Returns:
            GP sample of shape (n_points,)
        """
        kernel = Gaussian(gamma=gamma)
        cov_matrix = kernel(grid)

        regularization = 1e-10
        if noise is not None:
            regularization = max(regularization, noise**2)

        eye = torch.eye(
            cov_matrix.shape[0], device=self.device, dtype=self.dtype
        )
        cov_matrix += eye * regularization

        # Cholesky decomposition for sampling with progressive regularization
        max_tries = 10
        L = None
        for i in range(max_tries):  # pragma: no branch (last try raises)
            try:
                L = torch.linalg.cholesky(cov_matrix)
                break
            except torch.linalg.LinAlgError:  # pyright: ignore
                if i == max_tries - 1:
                    raise
                # Increase regularization and try again
                regularization *= 8
                cov_matrix = cov_matrix + eye * regularization

        # Satisfy the type checker
        assert L is not None

        z = torch.randn(
            cov_matrix.shape[0],
            device=self.device,
            dtype=self.dtype,
            generator=generator,
        )
        return L @ z

    def draw_gp_atoms(
        self,
        grid: torch.Tensor,
        seed: Optional[int] = None,
    ) -> None:
        """Draw the GP atom realizations that will be mixed to create samples.

        This method generates n_atoms GP realizations for both input and output
        spaces. These atoms are then linearly combined with random coefficients
        to create function pairs.

        Args:
            grid: Time points at which to evaluate the GPs, shape (n_points,)
            seed: Random seed for reproducibility. If None, uses current RNG state.

        Note:
            This method modifies the instance by storing the GP atoms in
            self.gp_input and self.gp_output.
        """
        # Create generator for reproducibility
        generator = torch.Generator(device=self.device)
        if seed is not None:
            generator.manual_seed(seed)

        # Store time points and move to device
        self.grid = grid.to(device=self.device, dtype=self.dtype)
        n_points = grid.shape[0]

        # Draw input GP atoms
        self.gp_input = torch.zeros(
            self.n_atoms, n_points, device=self.device, dtype=self.dtype
        )
        for i in range(self.n_atoms):
            self.gp_input[i] = self._sample_gp(
                self.grid, self.gamma_input[i], self.noise_input[i], generator
            )

        # Draw output GP atoms
        self.gp_output = torch.zeros(
            self.n_atoms, n_points, device=self.device, dtype=self.dtype
        )
        for i in range(self.n_atoms):
            self.gp_output[i] = self._sample_gp(
                self.grid,
                self.gamma_output[i],
                self.noise_output[i],
                generator,
            )

    def sample(
        self,
        n_samples: int,
        redraw_atoms: bool = False,
        seed_atoms: Optional[int] = None,
        seed_coefficients: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate n_samples pairs of input-output functions.

        Args:
            n_samples: Number of function pairs to generate
            redraw_atoms: If True, redraw the GP atoms before sampling.
                If False, uses existing atoms (must call draw_gp_atoms first).
            seed_atoms: Random seed for drawing GP atoms (only used if
                redraw_atoms=True or no atoms exist)
            seed_coefficients: Random seed for sampling mixing coefficients

        Returns:
            Tuple of (X, Y) where:
                - X: Input functions of shape (n_samples, n_points)
                - Y: Output functions of shape (n_samples, n_points)

        Raises:
            RuntimeError: If no GP atoms exist and redraw_atoms=False

        Example:
            >>> generator = SyntheticGPMixture(
            ...     n_atoms=4,
            ...     gamma_input=1.0,
            ...     gamma_output=1.0
            ... )
            >>> t = torch.linspace(0, 1, 100)
            >>> generator.draw_gp_atoms(t, seed=42)
            >>> X, Y = generator.sample(n_samples=50, seed_coefficients=123)
        """
        # Check if we need to draw atoms
        if self.gp_input is None or self.gp_output is None or redraw_atoms:
            if self.grid is None:
                raise RuntimeError(
                    "Must call draw_gp_atoms with time points before sampling, "
                    "or provide time points via the grid parameter"
                )
            self.draw_gp_atoms(self.grid, seed=seed_atoms)

        # Create generator for coefficients
        generator = torch.Generator(device=self.device)
        if seed_coefficients is not None:
            generator.manual_seed(seed_coefficients)

        # Sample random coefficients uniformly from [-scale/2, scale/2]
        coefficients = self.scale * (
            torch.rand(
                n_samples,
                self.n_atoms,
                device=self.device,
                dtype=self.dtype,
                generator=generator,
            )
            - 0.5
        )

        # Mix GP atoms with coefficients
        # These assertions are guaranteed by the check above
        assert self.gp_input is not None
        assert self.gp_output is not None
        X = coefficients @ self.gp_input
        Y = coefficients @ self.gp_output

        return X, Y
