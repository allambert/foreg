"""Functional outliers used in the experiments of the paper (Section 5).

Each function corrupts a fraction ``tau`` of the rows of a matrix of sampled
functions ``Y`` (shape (n, m)) and returns the corrupted copy together with
the indices of the corrupted rows. ``Y`` itself is never modified.

- Type 1 (global): ``y_i`` is replaced by ``-y_omega(i)`` where ``omega`` is
  a cyclic permutation of the corrupted indices.
- Type 2 (global): ``y_i`` is replaced by a random mixture of Gaussian
  processes; the original function is discarded.
- Type 3 (local): a fraction ``xi`` of the observations of ``y_i`` is
  replaced by uniform noise on ``[-b_max, b_max]``, ``b_max = max |Y|``.
"""

import math

import torch

from foreg.dataset.synthetic.gp_mixture import SyntheticGPMixture


def _generator(seed: int | None, device: torch.device) -> torch.Generator:
    generator = torch.Generator(device=device)
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    return generator


def _corrupted_indices(
    n: int, tau: float, generator: torch.Generator
) -> torch.Tensor:
    if not 0.0 <= tau <= 1.0:
        raise ValueError(f"tau must be in [0, 1], got {tau}")
    n_corrupted = math.floor(tau * n)
    perm = torch.randperm(n, generator=generator, device=generator.device)
    return perm[:n_corrupted]


def add_type1_outliers(
    Y: torch.Tensor, tau: float, seed: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Type 1: replace ``y_i`` by ``-y_omega(i)`` for corrupted indices.

    Args:
        Y: Sampled functions, shape (n, m).
        tau: Proportion of corrupted functions.
        seed: Random seed.

    Returns:
        Corrupted copy of ``Y`` and the corrupted indices.
    """
    generator = _generator(seed, Y.device)
    idx = _corrupted_indices(Y.shape[0], tau, generator)
    Y_out = Y.clone()
    Y_out[idx] = -Y[idx.roll(-1)]
    return Y_out, idx


def add_type2_outliers(
    Y: torch.Tensor,
    tau: float,
    thetas: torch.Tensor,
    gammas: list[float],
    intensity: float,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Type 2: replace ``y_i`` by ``sum_c a_ic g_c``.

    The outlier replaces the original function: it is not added to it.

    The ``g_c`` are Gaussian processes with Gaussian covariance
    ``exp(-gamma_c (theta - theta')^2)`` (``gamma_c = 1 / (2 sigma_c^2)`` with
    the paper's standard deviations) and ``a_ic ~ U([-intensity / 2,
    intensity / 2])``.

    Args:
        Y: Sampled functions, shape (n, m).
        tau: Proportion of corrupted functions.
        thetas: Sampling locations of ``Y``, shape (m,).
        gammas: One kernel parameter per Gaussian process.
        intensity: The paper's ``zeta``.
        seed: Random seed.

    Returns:
        Corrupted copy of ``Y`` and the corrupted indices.
    """
    generator = _generator(seed, Y.device)
    idx = _corrupted_indices(Y.shape[0], tau, generator)
    seeds = torch.randint(
        0, 2**62, (2,), generator=generator, device=Y.device
    ).tolist()
    mixture = SyntheticGPMixture(
        n_atoms=len(gammas),
        gamma_input=list(gammas),
        gamma_output=list(gammas),
        scale=intensity,
        device=Y.device,
        dtype=Y.dtype,
    )
    mixture.draw_gp_atoms(thetas, seed=seeds[0])
    _, outliers = mixture.sample(len(idx), seed_coefficients=seeds[1])
    Y_out = Y.clone()
    Y_out[idx] = outliers
    return Y_out, idx


def add_type3_outliers(
    Y: torch.Tensor, tau: float, xi: float, seed: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Type 3: replace a fraction ``xi`` of the observations by noise.

    Args:
        Y: Sampled functions, shape (n, m).
        tau: Proportion of corrupted functions.
        xi: Proportion of corrupted observations in each corrupted function.
        seed: Random seed.

    Returns:
        Corrupted copy of ``Y`` and the corrupted indices.
    """
    if not 0.0 <= xi <= 1.0:
        raise ValueError(f"xi must be in [0, 1], got {xi}")
    generator = _generator(seed, Y.device)
    n, m = Y.shape
    idx = _corrupted_indices(n, tau, generator)
    b_max = Y.abs().max()
    n_locs = math.floor(xi * m)
    Y_out = Y.clone()
    for i in idx.tolist():
        locs = torch.randperm(m, generator=generator, device=Y.device)
        locs = locs[:n_locs]
        noise = torch.rand(
            n_locs, generator=generator, device=Y.device, dtype=Y.dtype
        )
        Y_out[i, locs] = (2 * noise - 1) * b_max
    return Y_out, idx
