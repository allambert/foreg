"""Tests for the functional outlier generators."""

import pytest
import torch

from foreg.dataset import (
    add_type1_outliers,
    add_type2_outliers,
    add_type3_outliers,
)


@pytest.fixture
def Y():
    torch.manual_seed(0)
    return torch.randn(40, 25, dtype=torch.float64)


@pytest.fixture
def thetas():
    return torch.linspace(0, 1, 25, dtype=torch.float64)


def _corrupt_all(kind, Y, thetas, tau, seed=0):
    if kind == 1:
        return add_type1_outliers(Y, tau, seed=seed)
    if kind == 2:
        return add_type2_outliers(
            Y, tau, thetas, [200.0, 50.0], intensity=2.0, seed=seed
        )
    return add_type3_outliers(Y, tau, xi=0.2, seed=seed)


@pytest.mark.parametrize("kind", [1, 2, 3])
def test_only_selected_rows_change(kind, Y, thetas):
    Y_orig = Y.clone()
    Y_bad, idx = _corrupt_all(kind, Y, thetas, tau=0.25)
    assert torch.equal(Y, Y_orig)
    assert len(idx) == 10 and len(set(idx.tolist())) == 10
    mask = torch.zeros(len(Y), dtype=torch.bool)
    mask[idx] = True
    assert torch.equal(Y_bad[~mask], Y[~mask])
    assert not torch.equal(Y_bad[mask], Y[mask])


@pytest.mark.parametrize("kind", [1, 2, 3])
def test_reproducible_with_seed(kind, Y, thetas):
    a, ia = _corrupt_all(kind, Y, thetas, tau=0.3, seed=7)
    b, ib = _corrupt_all(kind, Y, thetas, tau=0.3, seed=7)
    assert torch.equal(a, b) and torch.equal(ia, ib)


@pytest.mark.parametrize("kind", [1, 2, 3])
def test_tau_zero_is_identity(kind, Y, thetas):
    Y_bad, idx = _corrupt_all(kind, Y, thetas, tau=0.0)
    assert torch.equal(Y_bad, Y) and len(idx) == 0


def test_type1_is_negated_cyclic_permutation(Y):
    Y_bad, idx = add_type1_outliers(Y, 0.2, seed=0)
    for j, i in enumerate(idx.tolist()):
        source = idx[(j + 1) % len(idx)]
        assert torch.equal(Y_bad[i], -Y[source])


def test_type3_is_local_and_bounded(Y):
    xi = 0.2
    Y_bad, idx = add_type3_outliers(Y, 0.5, xi=xi, seed=0)
    b_max = Y.abs().max()
    changed = (Y_bad != Y).sum(dim=1)
    assert torch.all(changed[idx] <= int(xi * Y.shape[1]))
    assert torch.all(Y_bad.abs() <= b_max)


def test_type2_intensity_bounds_mixture(Y, thetas):
    Y_bad, idx = add_type2_outliers(
        Y, 1.0, thetas, [1.0], intensity=0.0, seed=0
    )
    assert torch.all(Y_bad == 0)


@pytest.mark.parametrize("kind", [1, 2, 3])
@pytest.mark.parametrize("tau", [-0.1, 1.5])
def test_invalid_tau(kind, tau, Y, thetas):
    with pytest.raises(ValueError, match="tau"):
        _corrupt_all(kind, Y, thetas, tau=tau)


@pytest.mark.parametrize("xi", [-0.1, 1.5])
def test_type3_invalid_xi(xi, Y):
    with pytest.raises(ValueError, match="xi"):
        add_type3_outliers(Y, 0.3, xi=xi)


@pytest.mark.parametrize("kind", [1, 2, 3])
def test_without_seed(kind, Y, thetas):
    Y_bad, idx = _corrupt_all(kind, Y, thetas, tau=0.3, seed=None)
    assert Y_bad.shape == Y.shape and len(idx) == 12
