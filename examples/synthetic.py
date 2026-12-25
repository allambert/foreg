"""Compare the losses of the paper on the synthetic GP-mixture dataset.

Run with ``uv run python examples/synthetic.py``.

1. Sparsity: epsilon-insensitive losses on noisy outputs.
2. Robustness: Huber losses on outputs corrupted by local (Type 3)
   outliers.
"""

import math

import torch

from foreg import (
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

# Synthetic data (Appendix B.2 of the paper): GP standard deviations
# (0.05, 0.1, 0.5, 0.7), converted to gamma = 1 / (2 sigma^2).
gammas = [1 / (2 * s**2) for s in (0.05, 0.1, 0.5, 0.7)]
thetas = torch.linspace(0, 1, 100, dtype=torch.float64)
generator = SyntheticGPMixture(4, gammas, gammas, scale=1.0)
generator.draw_gp_atoms(thetas, seed=0)
X_train, Y_train = generator.sample(100, seed_coefficients=1)
X_test, Y_test = generator.sample(100, seed_coefficients=2)

kernel_x = Gaussian(0.01)
kernel_theta = Gaussian(100)


def fit_and_score(loss, lbda, Y, representation=None):
    model = FunctionalOutputRegressor(
        kernel_x,
        kernel_theta,
        loss=loss,
        lbda=lbda,
        representation=representation,
    )
    model.fit(X_train, Y, thetas)
    return nmse(Y_test, model.predict(X_test)), model


print("1. Sparsity with noisy outputs (noise std 0.5)")
noise = torch.Generator().manual_seed(3)
Y_noisy = Y_train + 0.5 * torch.randn(
    Y_train.shape, generator=noise, dtype=Y_train.dtype
)
for loss, representation in [
    (Square(), Splines()),
    (EpsilonInsensitive(0.5, p=2), Splines()),
    (EpsilonInsensitive(0.5, p=2), Eigen(30)),
    (EpsilonInsensitive(0.3, p=math.inf), Splines()),
]:
    score, model = fit_and_score(loss, 1e-4, Y_noisy, representation)
    print(
        f"  {loss!r:40} {representation!r:16} NMSE={score:.4f} "
        f"sparsity={model.sparsity_:.0%}"
    )

print("2. Robustness to local outliers (Type 3, tau=0.5, xi=0.3)")
Y_corrupted, _ = add_type3_outliers(Y_train, tau=0.5, xi=0.3, seed=0)
for loss, lbda in [
    (Square(), 1e-4),
    (Huber(0.01, p=2), 1e-6),
    (Huber(0.03, p=1), 1e-6),
]:
    score, model = fit_and_score(loss, lbda, Y_corrupted)
    print(
        f"  {loss!r:40} lbda={lbda:.0e} NMSE={score:.4f} "
        f"iterations={model.n_iter_}"
    )
