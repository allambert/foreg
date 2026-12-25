# foreg

[![codecov](https://codecov.io/gh/allambert/foreg/graph/badge.svg)](https://codecov.io/gh/allambert/foreg)

Functional output regression with kernels and convoluted losses, in PyTorch.

`foreg` implements the methods of
[Functional Output Regression with Infimal Convolution: Exploring the Huber and ε-insensitive Losses](https://proceedings.mlr.press/v162/lambert22a.html)
(Lambert, Bouche, Szabó, d'Alché-Buc, ICML 2022). It learns functions
`h: X → L²[Θ]` in a vector-valued RKHS with a decomposable kernel
`k_X(x, x') T_{k_Θ}`, with losses that promote:

- **robustness**: Huber losses `H_κ^p`, `p ∈ {1, 2}`. `p = 1` resists local
  outliers and `p = 2` resists global ones;
- **sparsity**: ε-insensitive losses `ℓ_ε^p`, `p ∈ {2, ∞}`. `p = 2` zeroes
  whole rows of dual coefficients and `p = ∞` zeroes individual entries.

## Installation

```bash
uv add git+https://github.com/allambert/foreg
# or: pip install git+https://github.com/allambert/foreg
```

The only dependency is `torch`.

## Quick start

```python
import torch
from foreg import FunctionalOutputRegressor, Huber
from foreg.dataset import SyntheticGPMixture
from foreg.kernel import Gaussian

thetas = torch.linspace(0, 1, 100, dtype=torch.float64)
gammas = [200.0, 50.0, 2.0, 1.0]
data = SyntheticGPMixture(4, gammas, gammas, scale=1.0)
data.draw_gp_atoms(thetas, seed=0)
X, Y = data.sample(100, seed_coefficients=1)  # Y has shape (100, 100)

model = FunctionalOutputRegressor(
    kernel_x=Gaussian(0.01),
    kernel_theta=Gaussian(100),
    loss=Huber(kappa=0.03, p=1),
    lbda=1e-6,
)
model.fit(X, Y, thetas)
Y_pred = model.predict(X)  # at the training locations
Y_fine = model.predict(X, torch.linspace(0, 1, 500, dtype=torch.float64))
```

See [`examples/synthetic.py`](examples/synthetic.py) for a comparison of all
the losses.

## What is implemented

| Component | Choices |
|---|---|
| Losses (`foreg`) | `Square()`, `Huber(kappa, p=1 \| 2)`, `EpsilonInsensitive(epsilon, p=2 \| math.inf)` |
| Representations of the dual variables (`foreg`) | `Splines()` (default, Section 3.1, supports every loss), `Eigen(n_eig)` (Section 3.2, losses with `p = 2` only) |
| Kernels (`foreg.kernel`) | `Gaussian(gamma)`, `Laplacian(gamma)` |
| Data (`foreg.dataset`) | `SyntheticGPMixture`, outliers `add_type1_outliers`, `add_type2_outliers`, `add_type3_outliers` |
| Metrics (`foreg.metrics`) | `mse`, `nmse` |

The square loss is solved in closed form through the eigendecompositions of
the two Gram matrices. The other losses are solved on the dual with
accelerated proximal gradient descent (FISTA with adaptive restart), using a
fixed step from the exact Lipschitz constant and starting from the
square-loss solution.

`FunctionalOutputRegressor` follows scikit-learn conventions (`fit`,
`predict`, `get_params`, `set_params`) without depending on it.

## Development

```bash
uv sync
uv run pytest
uv run ruff check && uv run ruff format
```

## Citation

```bibtex
@inproceedings{lambert22functional,
  title     = {Functional Output Regression with Infimal Convolution:
               Exploring the {H}uber and $\epsilon$-insensitive Losses},
  author    = {Lambert, Alex and Bouche, Dimitri and Szab{\'o}, Zolt{\'a}n
               and d'Alch{\'e}-Buc, Florence},
  booktitle = {Proceedings of the 39th International Conference on Machine
               Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {162},
  pages     = {11844--11867},
  year      = {2022},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v162/lambert22a.html}
}
```
