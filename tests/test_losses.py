"""Tests for the convoluted losses."""

import math

import pytest
import torch

from foreg.losses import EpsilonInsensitive, Huber, Square
from foreg.prox import (
    block_soft_threshold,
    project_l2_ball,
    project_linf_ball,
    soft_threshold,
)


@pytest.fixture
def residuals():
    torch.manual_seed(0)
    return torch.randn(50, 30, dtype=torch.float64)


def _mc_sq_norm(f):
    return f.pow(2).mean(-1)


def _inf_conv_via_prox(loss, f):
    """1/2 ||.||^2 [inf-conv] g evaluated at its minimizer prox_g(f).

    With Monte Carlo norms, ||z||^2 = 1/m sum z_j^2, the prox of g under
    this metric is computed with the Euclidean prox after rescaling.
    """
    m = f.shape[-1]
    if isinstance(loss, Huber):
        k = loss.kappa
        if loss.p == 2:  # g = kappa ||z||_2 = kappa / sqrt(m) |z|
            z = block_soft_threshold(f, k * math.sqrt(m))
            g = k * _mc_sq_norm(z).sqrt()
        else:  # g = kappa ||z||_1 = kappa / m sum |z_j|
            z = soft_threshold(f, k)
            g = k * z.abs().mean(-1)
    else:  # g = indicator of the epsilon p-ball, prox is projection
        eps = loss.epsilon
        if loss.p == 2:
            z = project_l2_ball(f, eps * math.sqrt(m))
        else:
            z = project_linf_ball(f, eps)
        g = 0.0
    return g + 0.5 * _mc_sq_norm(f - z)


@pytest.mark.parametrize(
    "loss",
    [
        Huber(0.5, p=2),
        Huber(0.5, p=1),
        EpsilonInsensitive(0.7, p=2),
        EpsilonInsensitive(0.7, p=math.inf),
    ],
)
def test_matches_infimal_convolution(loss, residuals):
    expected = _inf_conv_via_prox(loss, residuals)
    assert torch.allclose(loss(residuals), expected)


@pytest.mark.parametrize("p", [1, 2])
def test_huber_reduces_to_scalar_huber(p):
    r = torch.linspace(-3, 3, 61, dtype=torch.float64).unsqueeze(-1)
    k = 0.8
    scalar = torch.where(
        r.abs() <= k, 0.5 * r**2, k * r.abs() - 0.5 * k**2
    ).squeeze(-1)
    assert torch.allclose(Huber(k, p=p)(r), scalar)


@pytest.mark.parametrize("p", [2, math.inf])
def test_epsilon_reduces_to_scalar_epsilon(p):
    r = torch.linspace(-3, 3, 61, dtype=torch.float64).unsqueeze(-1)
    eps = 0.8
    scalar = 0.5 * torch.clamp(r.abs() - eps, min=0) ** 2
    assert torch.allclose(EpsilonInsensitive(eps, p=p)(r), scalar.squeeze(-1))


def test_limits_recover_square_loss(residuals):
    square = Square()(residuals)
    assert torch.allclose(Huber(1e6, p=2)(residuals), square)
    assert torch.allclose(Huber(1e6, p=1)(residuals), square)
    assert torch.allclose(EpsilonInsensitive(0.0, p=2)(residuals), square)
    assert torch.allclose(
        EpsilonInsensitive(0.0, p=math.inf)(residuals), square
    )


def test_invalid_parameters():
    with pytest.raises(ValueError):
        Huber(-1.0)
    with pytest.raises(ValueError):
        Huber(1.0, p=3)
    with pytest.raises(ValueError):
        EpsilonInsensitive(-1.0)
    with pytest.raises(ValueError):
        EpsilonInsensitive(1.0, p=1)


def test_dual_exponents():
    assert Huber(1.0, p=1).q == math.inf
    assert Huber(1.0, p=2).q == 2
    assert EpsilonInsensitive(1.0, p=2).q == 2
    assert EpsilonInsensitive(1.0, p=math.inf).q == 1
    assert Square().q is None


def test_square_dual_is_unconstrained():
    """``g* = 0``: the prox is the identity and the penalty vanishes."""
    A = torch.randn(5, 4, dtype=torch.float64)
    square = Square()
    assert torch.equal(square.prox(A, 0.1, 2.0, 3.0), A)
    assert square.dual_penalty(A, 2.0) == 0
