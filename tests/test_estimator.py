"""Tests for FunctionalOutputRegressor, checked against the paper's math."""

import math
import warnings

import pytest
import torch

from foreg import (
    ConvergenceWarning,
    Eigen,
    EpsilonInsensitive,
    FunctionalOutputRegressor,
    Huber,
    Splines,
    Square,
)
from foreg.dataset import SyntheticGPMixture, add_type3_outliers
from foreg.kernel import Gaussian
from foreg.metrics import nmse
from foreg.solver import apgd

LBDA = 1e-3
# Paper's standard deviations (0.05, 0.1, 0.5, 0.7) -> gamma = 1 / (2 s^2)
GAMMAS = [1 / (2 * s**2) for s in (0.05, 0.1, 0.5, 0.7)]

ALL_LOSSES = [
    Square(),
    Huber(0.05, p=2),
    Huber(0.05, p=1),
    EpsilonInsensitive(0.05, p=2),
    EpsilonInsensitive(0.05, p=math.inf),
]
Q2_LOSSES = [Square(), Huber(0.05, p=2), EpsilonInsensitive(0.05, p=2)]


@pytest.fixture(scope="module")
def data():
    thetas = torch.linspace(0, 1, 50, dtype=torch.float64)
    gen = SyntheticGPMixture(4, GAMMAS, GAMMAS, scale=1.0)
    gen.draw_gp_atoms(thetas, seed=0)
    X, Y = gen.sample(60, seed_coefficients=1)
    noise = torch.Generator().manual_seed(2)
    Y = Y + 0.05 * torch.randn(Y.shape, generator=noise, dtype=Y.dtype)
    return X[:40], Y[:40], X[40:], Y[40:], thetas


def make_model(loss, representation=None, **kwargs):
    return FunctionalOutputRegressor(
        Gaussian(0.02),
        Gaussian(100),
        loss=loss,
        lbda=LBDA,
        representation=representation,
        tol=1e-10,
        max_iter=50_000,
        **kwargs,
    )


def primal_objective(model, X, Y, loss):
    """1/n sum_i L(y_i - h(x_i)) + lbda/2 ||h||^2 (splines representation)."""
    n, m = Y.shape
    A, lbda = model.coef_, model.lbda
    K_x = model.kernel_x(X)
    K_t = model.kernel_theta(model.thetas_)
    h_norm_sq = torch.trace(K_x @ A @ K_t @ A.T) / (lbda * n * m) ** 2
    data_fit = loss(Y - model.predict(X)).mean()
    return data_fit + 0.5 * lbda * h_norm_sq


def dual_objective(model, loss):
    """Dual of Lemma 2.1 (without the indicator, which is 0 when feasible)."""
    problem = model.problem_
    A = model.coef_
    penalty = 0.0
    if loss.q is not None:
        penalty = loss.dual_penalty(A, problem.norm_scale(loss.q))
    return problem.smooth_value(A) / problem.objective_scale + penalty


def _thetas(data):
    return data[-1]


@pytest.mark.parametrize("lbda", [1e-3, 1e-6])
@pytest.mark.parametrize("loss", ALL_LOSSES, ids=repr)
def test_converged_solution_has_small_duality_gap(data, loss, lbda):
    """Strong duality: min primal = -(1/n) min dual. With the default
    tolerance, a converged fit has a relative duality gap of at most 1e-6,
    including for small lbda where each step barely moves the iterate."""
    X, Y, *_ = data
    model = make_model(loss).set_params(lbda=lbda, tol=1e-6)
    model.fit(X, Y, _thetas(data))
    assert model.converged_
    primal = primal_objective(model, X, Y, loss)
    gap = primal + dual_objective(model, loss) / Y.shape[0]
    assert -1e-10 <= gap.item() <= 1e-6 * primal.item() + 1e-12
    # The solver's own duality gap matches this independent computation.
    solver_gap, solver_primal = model.problem_.duality_gap(model.coef_, loss)
    assert solver_primal.item() == pytest.approx(primal.item(), rel=1e-10)
    assert solver_gap.item() == pytest.approx(gap.item(), abs=1e-12)


@pytest.mark.parametrize("representation", [Splines(), Eigen(50)], ids=repr)
def test_square_closed_form_is_stationary(data, representation):
    X, Y, *_ = data
    model = make_model(Square(), representation).fit(X, Y, _thetas(data))
    grad = model.problem_.grad(model.coef_)
    assert grad.abs().max() < 1e-8
    assert model.n_iter_ == 0


@pytest.mark.parametrize("representation", [Splines(), Eigen(20)], ids=repr)
@pytest.mark.parametrize(
    "loss",
    [
        Square(),
        Huber(1e6, p=2),
        Huber(1e6, p=1),
        EpsilonInsensitive(0.0, p=2),
        EpsilonInsensitive(0.0, p=math.inf),
    ],
    ids=repr,
)
def test_solver_reaches_square_loss_limit(data, loss, representation):
    """With a void constraint or penalty, the solver started from zero must
    find the closed-form square-loss solution."""
    if loss.q not in (None, 2) and isinstance(representation, Eigen):
        pytest.skip("Eigen only supports q = 2")
    X, Y, _, _, thetas = data
    problem = make_model(Square(), representation).fit(X, Y, thetas).problem_
    result = apgd(problem, loss, torch.zeros_like(problem.B), 50_000, 1e-12)
    assert result.converged and result.n_iter > 0
    expected = problem.solve_square()
    assert torch.allclose(result.A, expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("loss", Q2_LOSSES, ids=repr)
def test_eigen_full_rank_matches_splines(data, loss):
    """With r = m the two representations describe the same problem."""
    X, Y, X_test, _, thetas = data
    spl = make_model(loss, Splines()).fit(X, Y, thetas)
    eig = make_model(loss, Eigen(len(thetas))).fit(X, Y, thetas)
    assert torch.allclose(
        spl.predict(X_test), eig.predict(X_test), rtol=1e-5, atol=1e-7
    )


@pytest.mark.parametrize("loss", Q2_LOSSES, ids=repr)
def test_eigen_truncated_matches_splines_on_truncated_problem(data, loss):
    """Eigen(r) solves the spline problem where K_theta is replaced by its
    rank-r truncation and outputs by their projection on the top r
    eigenvectors. Built here independently of the Eigen code."""
    X, Y, X_test, _, thetas = data
    r, m = 10, len(thetas)
    vals, vecs = torch.linalg.eigh(Gaussian(100)(thetas) / m)
    V, delta = vecs.flip(1)[:, :r], vals.flip(0)[:r]
    K_r = m * V @ torch.diag(delta) @ V.T

    def truncated_kernel(t1, t2=None):
        assert t2 is None and t1 is thetas
        return K_r

    spl = make_model(loss, Splines())
    spl.set_params(kernel_theta=truncated_kernel)
    spl.fit(X, Y @ V @ V.T, thetas)
    eig = make_model(loss, Eigen(r)).fit(X, Y, thetas)
    assert torch.allclose(
        spl.predict(X_test), eig.predict(X_test), rtol=1e-5, atol=1e-7
    )


@pytest.mark.parametrize(
    "loss", [Huber(0.1, p=1), EpsilonInsensitive(0.1, p=math.inf)], ids=repr
)
def test_eigen_rejects_non_euclidean_losses(data, loss):
    X, Y, *_ = data
    with pytest.raises(ValueError, match="q = 2"):
        make_model(loss, Eigen(10)).fit(X, Y, _thetas(data))


@pytest.mark.parametrize("representation", [Splines(), Eigen(20)], ids=repr)
def test_predict_at_training_locations(data, representation):
    X, Y, X_test, _, thetas = data
    model = make_model(Huber(0.05, p=2), representation).fit(X, Y, thetas)
    assert torch.allclose(model.predict(X_test), model.predict(X_test, thetas))
    finer = torch.linspace(0, 1, 97, dtype=torch.float64)
    assert model.predict(X_test, finer).shape == (X_test.shape[0], 97)


def test_huber_constraints_hold(data):
    X, Y, *_ = data
    m = Y.shape[1]
    kappa = 0.01
    A2 = make_model(Huber(kappa, p=2)).fit(X, Y, _thetas(data)).coef_
    assert torch.all(A2.norm(dim=1) <= math.sqrt(m) * kappa * (1 + 1e-12))
    A1 = make_model(Huber(kappa, p=1)).fit(X, Y, _thetas(data)).coef_
    assert torch.all(A1.abs() <= kappa * (1 + 1e-12))


@pytest.mark.parametrize(
    "loss",
    [EpsilonInsensitive(0.2, p=2), EpsilonInsensitive(0.2, p=math.inf)],
    ids=repr,
)
def test_epsilon_loss_induces_sparsity(data, loss):
    X, Y, *_ = data
    model = make_model(loss).fit(X, Y, _thetas(data))
    assert 0.0 < model.sparsity_ < 1.0
    huge = make_model(type(loss)(1e3, p=loss.p)).fit(X, Y, _thetas(data))
    assert huge.sparsity_ == 1.0
    assert torch.all(huge.predict(X) == 0)


def test_huber_p1_robust_to_local_outliers(data):
    """Section 5: on Type 3 (local) outliers, H^1 beats H^2 which beats the
    square loss. Hyperparameters are the best of a small (lbda, kappa) grid
    for each loss, as the paper selects them by cross-validation."""
    X, Y, X_test, Y_test, thetas = data
    Y_bad, _ = add_type3_outliers(Y, tau=0.5, xi=0.3, seed=0)

    def score(loss, lbda):
        model = make_model(loss).set_params(lbda=lbda, tol=1e-6)
        return nmse(Y_test, model.fit(X, Y_bad, thetas).predict(X_test))

    square = score(Square(), 1e-4)
    huber2 = score(Huber(0.01, p=2), 1e-6)
    huber1 = score(Huber(0.03, p=1), 1e-6)
    assert huber1 < huber2 < square


def test_convergence_warning(data):
    X, Y, *_ = data
    model = make_model(Huber(0.01, p=1))
    model.max_iter = 1
    with pytest.warns(ConvergenceWarning):
        model.fit(X, Y, _thetas(data))
    assert not model.converged_


def test_no_warning_for_square_loss(data):
    X, Y, *_ = data
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make_model(Square()).fit(X, Y, _thetas(data))


def test_params_roundtrip():
    model = make_model(Square())
    params = model.get_params()
    assert params["lbda"] == LBDA
    model.set_params(lbda=0.5, loss=Huber(1.0))
    assert model.lbda == 0.5 and isinstance(model.loss, Huber)
    with pytest.raises(ValueError):
        model.set_params(unknown=1)


def test_input_validation(data):
    X, Y, *_ = data
    thetas = _thetas(data)
    with pytest.raises(ValueError):
        make_model(Square()).fit(X, Y[:, :-1], thetas)
    with pytest.raises(ValueError):
        make_model(Square()).fit(X[:-1], Y, thetas)
    with pytest.raises(RuntimeError):
        make_model(Square()).predict(X)
    with pytest.raises(RuntimeError):
        make_model(Square()).sparsity_
    with pytest.raises(ValueError, match="lbda"):
        make_model(Square()).set_params(lbda=0.0).fit(X, Y, thetas)


def test_eigen_validation(data):
    X, Y, *_ = data
    with pytest.raises(ValueError, match="positive"):
        Eigen(0)
    with pytest.raises(ValueError, match="exceeds"):
        make_model(Square(), Eigen(Y.shape[1] + 1)).fit(X, Y, _thetas(data))


def test_repr():
    model = make_model(Huber(0.1, p=1), Eigen(5))
    assert repr(model) == (
        "FunctionalOutputRegressor(loss=Huber(kappa=0.1, p=1), "
        "lbda=0.001, representation=Eigen(n_eig=5))"
    )
