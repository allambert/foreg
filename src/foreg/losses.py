"""Convoluted losses on the output space ``Y = L^2[Theta, mu]``.

Every loss has the form ``L = 1/2 ||.||^2 [inf-conv] g``, so the dual of the
learning problem only differs from the square-loss dual by ``g*``:

- ``Square``: ``g* = 0``.
- ``Huber(kappa, p)``: ``g* = indicator(||.||_q <= kappa)`` (Prop. 3.3).
- ``EpsilonInsensitive(epsilon, p)``: ``g* = epsilon ||.||_q`` (Prop. 4.2).

with ``q`` the conjugate exponent of ``p``.

Functions are handled through their values on a grid of ``m`` locations, and
integrals over ``Theta`` are approximated by Monte Carlo averages, as in the
paper: ``||f||_q ~ (1/m sum_j |f(theta_j)|^q)^(1/q)``. Representations of the
dual variables tell the loss how the q-norm of a dual variable relates to the
q-norm of its coefficient vector through ``norm_scale``:
``||alpha_i||_q = ||a_i||_q / norm_scale``.
"""

from abc import ABC, abstractmethod
import math

import torch

from foreg.prox import (
    block_soft_threshold,
    project_l2_ball,
    project_linf_ball,
    soft_threshold,
)


def _mc_l2_norm(residuals: torch.Tensor) -> torch.Tensor:
    """Monte Carlo L2 norm of each row of sampled functions."""
    return residuals.pow(2).mean(dim=-1).sqrt()


class Loss(ABC):
    """Base class for convoluted losses."""

    #: Dual exponent ``q`` of the norm appearing in ``g*`` (None if unused).
    q: float | None = None

    @abstractmethod
    def __call__(self, residuals: torch.Tensor) -> torch.Tensor:
        """Loss of each sampled residual function.

        Args:
            residuals: Tensor of shape (n, m), values of ``y_i - h(x_i)`` on
                the grid of locations.

        Returns:
            Tensor of shape (n,).
        """

    @abstractmethod
    def prox(
        self,
        A: torch.Tensor,
        step: float,
        norm_scale: float,
        objective_scale: float,
    ) -> torch.Tensor:
        """Proximal step on the dual coefficients.

        Computes the prox of ``step * objective_scale * sum_i g*(alpha_i)``,
        with ``||alpha_i||_q = ||a_i||_q / norm_scale``.
        """

    @abstractmethod
    def dual_penalty(self, A: torch.Tensor, norm_scale: float) -> torch.Tensor:
        """Value of ``sum_i g*(alpha_i)`` (0 on the feasible set if any)."""


class Square(Loss):
    """Square loss ``1/2 ||f||^2``."""

    def __call__(self, residuals: torch.Tensor) -> torch.Tensor:
        return 0.5 * residuals.pow(2).mean(dim=-1)

    def prox(self, A, step, norm_scale, objective_scale):
        return A

    def dual_penalty(self, A, norm_scale):
        return A.new_zeros(())

    def __repr__(self) -> str:
        return "Square()"


class Huber(Loss):
    """Huber loss ``H_kappa^p = 1/2 ||.||^2 [inf-conv] kappa ||.||_p``.

    Definition 3.1 of the paper. Supported: ``p = 1`` (robust to local
    outliers) and ``p = 2`` (robust to global outliers).

    Args:
        kappa: Positive threshold.
        p: 1 or 2.
    """

    def __init__(self, kappa: float, p: float = 2) -> None:
        if kappa <= 0:
            raise ValueError(f"kappa must be positive, got {kappa}")
        if p not in (1, 2):
            raise ValueError(f"p must be 1 or 2, got {p}")
        self.kappa = kappa
        self.p = p
        self.q = math.inf if p == 1 else 2

    def __call__(self, residuals: torch.Tensor) -> torch.Tensor:
        k = self.kappa
        if self.p == 2:
            norms = _mc_l2_norm(residuals)
            return torch.where(
                norms <= k, 0.5 * norms**2, k * norms - 0.5 * k**2
            )
        # p = 1: projection onto the inf-ball is point-wise, so the loss is
        # the integral of the scalar Huber loss (Prop. 3.2).
        r = residuals.abs()
        pointwise = torch.where(r <= k, 0.5 * r**2, k * r - 0.5 * k**2)
        return pointwise.mean(dim=-1)

    def prox(self, A, step, norm_scale, objective_scale):
        radius = norm_scale * self.kappa
        if self.q == 2:
            return project_l2_ball(A, radius)
        return project_linf_ball(A, radius)

    def dual_penalty(self, A, norm_scale):
        return A.new_zeros(())

    def __repr__(self) -> str:
        return f"Huber(kappa={self.kappa}, p={self.p})"


class EpsilonInsensitive(Loss):
    """Epsilon-insensitive square loss ``1/2 ||.||^2 [inf-conv] i_{B_eps^p}``.

    Definition 4.1 of the paper. Supported: ``p = 2`` (row-wise sparsity of
    the dual coefficients) and ``p = inf`` (entry-wise sparsity).

    Args:
        epsilon: Non-negative insensitivity radius.
        p: 2 or ``math.inf``.
    """

    def __init__(self, epsilon: float, p: float = 2) -> None:
        if epsilon < 0:
            raise ValueError(f"epsilon must be non-negative, got {epsilon}")
        if p not in (2, math.inf):
            raise ValueError(f"p must be 2 or math.inf, got {p}")
        self.epsilon = epsilon
        self.p = p
        self.q = 2 if p == 2 else 1

    def __call__(self, residuals: torch.Tensor) -> torch.Tensor:
        eps = self.epsilon
        if self.p == 2:
            norms = _mc_l2_norm(residuals)
            return 0.5 * torch.clamp(norms - eps, min=0.0) ** 2
        # p = inf: point-wise projection onto [-eps, eps] (Prop. 4.1).
        excess = torch.clamp(residuals.abs() - eps, min=0.0)
        return 0.5 * excess.pow(2).mean(dim=-1)

    def prox(self, A, step, norm_scale, objective_scale):
        threshold = step * objective_scale * self.epsilon / norm_scale
        if self.q == 2:
            return block_soft_threshold(A, threshold)
        return soft_threshold(A, threshold)

    def dual_penalty(self, A, norm_scale):
        norms = torch.linalg.vector_norm(A, ord=self.q, dim=-1)
        return self.epsilon * norms.sum() / norm_scale

    def __repr__(self) -> str:
        return f"EpsilonInsensitive(epsilon={self.epsilon}, p={self.p})"
