"""Accelerated proximal gradient descent on the dual problem."""

from dataclasses import dataclass
import math

import torch

from foreg.losses import Loss
from foreg.representation import DualProblem


class ConvergenceWarning(UserWarning):
    """The solver stopped before reaching the requested tolerance."""


@dataclass
class SolverResult:
    """Output of :func:`apgd`.

    Attributes:
        A: Final coefficients.
        n_iter: Number of iterations performed.
        converged: Whether the stopping criterion was met.
    """

    A: torch.Tensor
    n_iter: int
    converged: bool


def apgd(
    problem: DualProblem,
    loss: Loss,
    A0: torch.Tensor,
    max_iter: int = 10_000,
    tol: float = 1e-6,
    check_every: int = 10,
) -> SolverResult:
    """Minimize ``smooth(A) + objective_scale * sum_i g*(alpha_i)``.

    FISTA (Beck & Teboulle, 2009) with constant step ``1 / L`` and
    gradient-based adaptive restart (O'Donoghue & Candes, 2015), as used in
    the paper (Algorithms 1 and 2).

    Args:
        problem: Dual problem built by a representation.
        loss: Loss defining the proximal step.
        A0: Initial coefficients (e.g. the square-loss solution).
        max_iter: Maximum number of iterations.
        tol: Stop when the duality gap is at most ``tol`` times the primal
            objective.
        check_every: Number of iterations between two duality gap checks.
    """
    step = 1.0 / problem.lipschitz
    norm_scale = 1.0 if loss.q is None else problem.norm_scale(loss.q)
    atol = 100 * torch.finfo(A0.dtype).eps

    def prox_grad(V: torch.Tensor) -> torch.Tensor:
        return loss.prox(
            V - step * problem.grad(V),
            step,
            norm_scale,
            problem.objective_scale,
        )

    def has_converged(A: torch.Tensor) -> bool:
        gap, primal = problem.duality_gap(A, loss)
        return bool(gap <= tol * primal + atol)

    A = loss.prox(A0, step, norm_scale, problem.objective_scale)
    if has_converged(A):
        return SolverResult(A, 0, True)
    A_prev = A
    t = 1.0
    for k in range(1, max_iter + 1):
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        V = A + ((t - 1.0) / t_next) * (A - A_prev)
        A_next = prox_grad(V)
        # Restart when the momentum points against the descent direction.
        if ((V - A_next) * (A_next - A)).sum() > 0:
            t_next = 1.0
            A_next = prox_grad(A)
        A_prev, A, t = A, A_next, t_next
        if (k % check_every == 0 or k == max_iter) and has_converged(A):
            return SolverResult(A, k, True)
    return SolverResult(A, max_iter, False)
