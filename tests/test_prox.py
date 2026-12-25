"""Tests for the proximal operators."""

import pytest
import torch

from foreg.prox import (
    block_soft_threshold,
    project_l2_ball,
    project_linf_ball,
    soft_threshold,
)


@pytest.fixture
def A():
    torch.manual_seed(0)
    return 3 * torch.randn(20, 7, dtype=torch.float64)


@pytest.mark.parametrize(
    "project, norm_ord",
    [(project_l2_ball, 2), (project_linf_ball, float("inf"))],
)
def test_projection_is_feasible_and_optimal(A, project, norm_ord):
    radius = 1.5
    P = project(A, radius)
    norms = torch.linalg.vector_norm(P, ord=norm_ord, dim=-1)
    assert torch.all(norms <= radius + 1e-12)
    # Variational inequality: <A - P, Z - P> <= 0 for feasible Z.
    torch.manual_seed(1)
    for _ in range(20):
        Z = project(10 * torch.randn_like(A), radius)
        assert torch.all(((A - P) * (Z - P)).sum(-1) <= 1e-10)


def test_projection_keeps_points_inside_ball(A):
    small = A / 100
    assert torch.equal(project_l2_ball(small, 10.0), small)
    assert torch.equal(project_linf_ball(small, 10.0), small)


@pytest.mark.parametrize(
    "prox, project",
    [
        (block_soft_threshold, project_l2_ball),
        (soft_threshold, project_linf_ball),
    ],
)
def test_moreau_decomposition(A, prox, project):
    """prox of tau ||.||_q equals identity minus projection on the dual
    ball of radius tau (q = 2 <-> 2, q = 1 <-> inf)."""
    tau = 2.0
    assert torch.allclose(prox(A, tau), A - project(A, tau))


def test_thresholds_create_sparsity(A):
    assert torch.all(block_soft_threshold(A, 1e6) == 0)
    assert torch.all(soft_threshold(A, 1e6) == 0)


def test_inputs_not_modified(A):
    A_copy = A.clone()
    for f in (
        project_l2_ball,
        project_linf_ball,
        block_soft_threshold,
        soft_threshold,
    ):
        f(A, 1.0)
    assert torch.equal(A, A_copy)


def test_zero_rows_are_handled(A):
    A = A.clone()
    A[0] = 0
    assert torch.all(torch.isfinite(project_l2_ball(A, 1.0)))
    assert torch.all(block_soft_threshold(A, 1.0)[0] == 0)
