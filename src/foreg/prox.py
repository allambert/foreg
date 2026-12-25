"""Proximal operators acting row-wise on a matrix of dual coefficients.

Each row ``A[i]`` encodes one dual variable ``alpha_i``. None of these
functions modify their input.
"""

import torch


def project_l2_ball(A: torch.Tensor, radius: float) -> torch.Tensor:
    """Project each row of ``A`` onto the Euclidean ball of given radius.

    Proposition 3.4 of the paper, ``q = 2``.
    """
    norms = torch.linalg.vector_norm(A, dim=-1, keepdim=True)
    factor = torch.clamp(radius / norms.clamp_min(1e-300), max=1.0)
    return A * factor


def project_linf_ball(A: torch.Tensor, radius: float) -> torch.Tensor:
    """Project each entry of ``A`` onto ``[-radius, radius]``.

    Proposition 3.4 of the paper, ``q = inf``.
    """
    return A.clamp(-radius, radius)


def block_soft_threshold(A: torch.Tensor, threshold: float) -> torch.Tensor:
    """Proximal operator of ``threshold * ||.||_2`` applied to each row.

    Proposition 4.3 of the paper, ``q = 2``. Rows whose norm is below
    ``threshold`` are set to zero.
    """
    norms = torch.linalg.vector_norm(A, dim=-1, keepdim=True)
    factor = torch.clamp(1.0 - threshold / norms.clamp_min(1e-300), min=0.0)
    return A * factor


def soft_threshold(A: torch.Tensor, threshold: float) -> torch.Tensor:
    """Proximal operator of ``threshold * ||.||_1`` (entry-wise).

    Proposition 4.3 of the paper, ``q = 1``.
    """
    return torch.sign(A) * torch.clamp(A.abs() - threshold, min=0.0)
