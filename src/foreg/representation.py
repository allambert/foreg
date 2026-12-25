"""Finite-dimensional representations of the functional dual variables.

The dual of the learning problem (Lemma 2.1) is

    min_A  sum_i [1/2 ||alpha_i||^2 - <alpha_i, y_i>]
           + 1/(2 lbda n) sum_ij k_X(x_i, x_j) <alpha_i, T alpha_j>
           + sum_i g*(alpha_i),

with ``T`` the integral operator of ``k_Theta``. A representation turns the
smooth part into a quadratic form over a coefficient matrix ``A`` (see Table 1
of the paper) and gives the matching prediction formula.

Two representations are available:

- ``Splines``: dual variables are linear splines with knots at the sampling
  locations; integrals are Monte Carlo averages (Section 3.1).
- ``Eigen``: dual variables live on the top eigenfunctions of the sampled
  integral operator (Section 3.2); only for losses with ``q = 2``.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from foreg.losses import Loss


def _sym_eigh(K: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigendecomposition of a PSD matrix, eigenvalues clamped at zero."""
    vals, vecs = torch.linalg.eigh(K)
    return vals.clamp_min(0.0), vecs


@dataclass
class DualProblem:
    """Quadratic dual problem ``1/2 ||A||^2 - <A, B> + c/2 Tr(K A M A^T)``.

    The objective is the paper's dual multiplied by ``objective_scale``. The
    matrices are given through eigendecompositions ``K = U diag(s) U^T`` and
    ``M = W diag(t) W^T`` so that the gradient, its Lipschitz constant and
    the square-loss solution all come from the same quantities.

    Attributes:
        B: Linear term, shape (n, r).
        K_x: Input Gram matrix, shape (n, n).
        M: Output matrix, shape (r, r).
        c: Constant in front of the quadratic term.
        objective_scale: Factor between this objective and the paper's dual.
        norm_scale: Callable ``q -> s`` with ``||alpha_i||_q = ||a_i||_q / s``.
        output_map: Callable ``(A, K_theta_new) -> C`` such that predictions
            at new inputs are ``K_x(X_new, X_train) @ C``, where
            ``K_theta_new = k_Theta(train locations, new locations)``.
        lbda: Regularization parameter.
        residual_scale: Factor turning a row of ``B - c K A M`` (a residual
            in the representation's coordinates) into the input expected by
            the losses, whose norms are Monte Carlo averages over its entries.
    """

    B: torch.Tensor
    K_x: torch.Tensor
    M: torch.Tensor
    c: float
    objective_scale: float
    norm_scale: Callable[[float], float]
    output_map: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    eig_x: tuple[torch.Tensor, torch.Tensor]
    eig_m: tuple[torch.Tensor, torch.Tensor]
    lbda: float
    residual_scale: float = 1.0

    @property
    def lipschitz(self) -> float:
        """Lipschitz constant of the gradient of the smooth part."""
        s_max = self.eig_x[0].max().item()
        t_max = self.eig_m[0].max().item()
        return 1.0 + self.c * s_max * t_max

    def grad(self, A: torch.Tensor) -> torch.Tensor:
        return A - self.B + self.c * (self.K_x @ A @ self.M)

    def smooth_value(self, A: torch.Tensor) -> torch.Tensor:
        quad = (A * (self.K_x @ A @ self.M)).sum()
        return 0.5 * (A * A).sum() - (A * self.B).sum() + 0.5 * self.c * quad

    def duality_gap(
        self, A: torch.Tensor, loss: "Loss"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Duality gap and primal value at dual coefficients ``A``.

        The primal objective is ``1/n sum_i L(y_i - h(x_i)) + lbda/2
        ||h||^2`` with ``h`` built from ``A``; its minimum equals minus
        ``1/n`` times the minimum of the dual of Lemma 2.1. ``A`` must
        satisfy the loss constraints (true after any proximal step).

        Returns:
            ``(gap, primal)``, both scalar tensors; ``gap >= 0`` up to
            rounding and vanishes at the optimum.
        """
        n = self.B.shape[0]
        KAM = self.K_x @ A @ self.M
        quad = (A * KAM).sum()
        residuals = (self.B - self.c * KAM) * self.residual_scale
        h_norm_sq = self.c**2 * quad
        primal = loss(residuals).mean() + 0.5 * self.lbda * h_norm_sq
        smooth = 0.5 * (A * A).sum() - (A * self.B).sum() + 0.5 * self.c * quad
        dual = smooth / self.objective_scale
        if loss.q is not None:
            dual = dual + loss.dual_penalty(A, self.norm_scale(loss.q))
        return primal + dual / n, primal

    def solve_square(self) -> torch.Tensor:
        """Minimizer of the smooth part (square loss), in closed form.

        Solves the Sylvester equation ``A + c K A M = B`` in the joint
        eigenbasis of ``K`` and ``M``.
        """
        s, U = self.eig_x
        t, W = self.eig_m
        B_tilde = U.T @ self.B @ W
        A_tilde = B_tilde / (1.0 + self.c * s[:, None] * t[None, :])
        return U @ A_tilde @ W.T


class Representation(ABC):
    """Base class for dual variable representations."""

    @abstractmethod
    def build(
        self,
        K_x: torch.Tensor,
        K_theta: torch.Tensor,
        Y: torch.Tensor,
        lbda: float,
    ) -> DualProblem:
        """Build the dual problem from Gram matrices and sampled outputs.

        Args:
            K_x: Input Gram matrix, shape (n, n).
            K_theta: Gram matrix of ``k_Theta`` on the m locations, (m, m).
            Y: Sampled output functions, shape (n, m).
            lbda: Regularization parameter.
        """


class Splines(Representation):
    """Linear splines with knots at the sampling locations (Section 3.1).

    Coefficients ``A[i, j] = alpha_i(theta_j)``, shape (n, m). Supports every
    loss. The objective is the paper's dual multiplied by ``m``, which gives
    Problem (3.5): ``Tr(1/2 A A^T - A Y^T + 1/(2 lbda n m) K_x A K_theta
    A^T)``.
    """

    def build(self, K_x, K_theta, Y, lbda):
        n, m = Y.shape

        def norm_scale(q: float) -> float:
            return 1.0 if math.isinf(q) else m ** (1.0 / q)

        return DualProblem(
            B=Y,
            K_x=K_x,
            M=K_theta,
            c=1.0 / (lbda * n * m),
            objective_scale=m,
            norm_scale=norm_scale,
            # h(x)(theta) = 1/(lbda n m) sum_ij k_X(x, x_i) a_ij k(theta, theta_j)
            output_map=lambda A, K_new: A @ K_new / (lbda * n * m),
            eig_x=_sym_eigh(K_x),
            eig_m=_sym_eigh(K_theta),
            lbda=lbda,
        )

    def __repr__(self) -> str:
        return "Splines()"


class Eigen(Representation):
    """Truncated eigenbasis of the sampled integral operator (Section 3.2).

    The eigenpairs ``(delta_j, psi_j)`` of ``T`` are approximated from those
    of ``K_theta / m``, with ``psi_j`` normalized in ``L^2`` and extended to
    the whole of ``Theta`` by the Nystrom formula. Coefficients ``A[i, j] =
    <alpha_i, psi_j>``, shape (n, n_eig). Only supports losses with ``q = 2``
    (``Huber(p=2)``, ``EpsilonInsensitive(p=2)``, ``Square``).

    Args:
        n_eig: Number of eigenfunctions kept (``r`` in the paper).
    """

    def __init__(self, n_eig: int) -> None:
        if n_eig < 1:
            raise ValueError(f"n_eig must be positive, got {n_eig}")
        self.n_eig = n_eig

    def build(self, K_x, K_theta, Y, lbda):
        n, m = Y.shape
        if self.n_eig > m:
            raise ValueError(
                f"n_eig={self.n_eig} exceeds the number of locations m={m}"
            )
        vals, vecs = _sym_eigh(K_theta / m)
        # eigh returns ascending eigenvalues: keep the largest n_eig.
        delta = vals.flip(0)[: self.n_eig]
        V = vecs.flip(1)[:, : self.n_eig]

        def norm_scale(q: float) -> float:
            if q != 2:
                raise ValueError(
                    "The Eigen representation only supports losses with "
                    "q = 2: Square, Huber(p=2), EpsilonInsensitive(p=2)."
                )
            return 1.0

        eye = torch.eye(self.n_eig, dtype=Y.dtype, device=Y.device)
        return DualProblem(
            # R_ij = <y_i, psi_j>, with psi_j(theta_l) = sqrt(m) V_lj.
            B=Y @ V / math.sqrt(m),
            K_x=K_x,
            M=torch.diag(delta),
            c=1.0 / (lbda * n),
            objective_scale=1.0,
            norm_scale=norm_scale,
            # h(x)(theta) = 1/(lbda n) sum_ij k_X(x, x_i) a_ij delta_j
            # psi_j(theta), with the Nystrom extension
            # delta_j psi_j(theta) = 1/sqrt(m) sum_l k(theta, theta_l) V_lj.
            output_map=lambda A, K_new: (
                A @ (V.T @ K_new) / (math.sqrt(m) * lbda * n)
            ),
            eig_x=_sym_eigh(K_x),
            eig_m=(delta, eye),
            lbda=lbda,
            # Coordinates on an orthonormal basis: Euclidean norms, while
            # losses average over entries.
            residual_scale=math.sqrt(self.n_eig),
        )

    def __repr__(self) -> str:
        return f"Eigen(n_eig={self.n_eig})"
