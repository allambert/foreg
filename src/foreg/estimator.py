"""Functional output regression with convoluted losses."""

from collections.abc import Callable
from typing import Any
import warnings

import torch

from foreg.losses import Loss, Square
from foreg.representation import DualProblem, Representation, Splines
from foreg.solver import ConvergenceWarning, apgd

Kernel = Callable[..., torch.Tensor]


class FunctionalOutputRegressor:
    """Kernel ridge regression with functional outputs.

    Solves, over the vector-valued RKHS of the decomposable kernel
    ``K(x, x') = k_X(x, x') T_{k_Theta}``,

        min_h  1/n sum_i L(y_i - h(x_i)) + lbda/2 ||h||^2,

    through its dual (Lemma 2.1 of Lambert et al., ICML 2022). The square
    loss is solved in closed form; the Huber and epsilon-insensitive losses
    are solved with accelerated proximal gradient descent initialized at the
    square-loss solution.

    Args:
        kernel_x: Kernel on inputs, called as ``kernel_x(X1, X2)``.
        kernel_theta: Kernel on output locations, called as
            ``kernel_theta(thetas1, thetas2)``.
        loss: ``Square()``, ``Huber(kappa, p)`` or
            ``EpsilonInsensitive(epsilon, p)``. Defaults to ``Square()``.
        lbda: Regularization parameter.
        representation: ``Splines()`` (default) or ``Eigen(n_eig)``.
        max_iter: Maximum number of solver iterations.
        tol: Relative duality gap at which the solver stops.

    Attributes:
        coef_: Dual coefficients ``A`` after ``fit``.
        n_iter_: Number of solver iterations (0 for the closed form).
        converged_: Whether the solver reached ``tol``.

    Example:
        >>> from foreg import FunctionalOutputRegressor, Huber
        >>> from foreg.kernel import Gaussian
        >>> model = FunctionalOutputRegressor(
        ...     Gaussian(0.01), Gaussian(100), loss=Huber(0.1, p=1), lbda=1e-5
        ... )
        >>> model.fit(X, Y, thetas)  # Y has shape (n, len(thetas))
        >>> Y_pred = model.predict(X_test)
    """

    def __init__(
        self,
        kernel_x: Kernel,
        kernel_theta: Kernel,
        loss: Loss | None = None,
        lbda: float = 1e-3,
        representation: Representation | None = None,
        max_iter: int = 10_000,
        tol: float = 1e-6,
    ) -> None:
        self.kernel_x = kernel_x
        self.kernel_theta = kernel_theta
        self.loss = loss
        self.lbda = lbda
        self.representation = representation
        self.max_iter = max_iter
        self.tol = tol

    # scikit-learn style parameter handling, without depending on it.
    _param_names = (
        "kernel_x",
        "kernel_theta",
        "loss",
        "lbda",
        "representation",
        "max_iter",
        "tol",
    )

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self._param_names}

    def set_params(self, **params: Any) -> "FunctionalOutputRegressor":
        for name, value in params.items():
            if name not in self._param_names:
                raise ValueError(f"Unknown parameter {name!r}")
            setattr(self, name, value)
        return self

    def fit(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        thetas: torch.Tensor,
    ) -> "FunctionalOutputRegressor":
        """Fit the model.

        Args:
            X: Inputs, any shape accepted by ``kernel_x``, with n rows.
            Y: Output functions sampled at ``thetas``, shape (n, m).
            thetas: Sampling locations, shape (m,) or (m, d).
        """
        if self.lbda <= 0:
            raise ValueError(f"lbda must be positive, got {self.lbda}")
        if Y.ndim != 2 or Y.shape[1] != thetas.shape[0]:
            raise ValueError(
                f"Y must have shape (n, m) with m = len(thetas) = "
                f"{thetas.shape[0]}, got {tuple(Y.shape)}"
            )
        if X.shape[0] != Y.shape[0]:
            raise ValueError(
                f"X and Y have different numbers of samples: "
                f"{X.shape[0]} and {Y.shape[0]}"
            )
        loss = Square() if self.loss is None else self.loss
        representation = (
            Splines() if self.representation is None else self.representation
        )

        K_x = self.kernel_x(X)
        K_theta = self.kernel_theta(thetas)
        problem = representation.build(K_x, K_theta, Y, self.lbda)
        if loss.q is not None:
            problem.norm_scale(loss.q)  # fail early if unsupported

        A = problem.solve_square()
        n_iter, converged = 0, True
        if not isinstance(loss, Square):
            result = apgd(problem, loss, A, self.max_iter, self.tol)
            A, n_iter, converged = result.A, result.n_iter, result.converged
            if not converged:
                warnings.warn(
                    f"Solver did not converge in {self.max_iter} iterations; "
                    "increase max_iter or tol.",
                    ConvergenceWarning,
                    stacklevel=2,
                )

        self.X_train_ = X
        self.thetas_ = thetas
        self.coef_ = A
        self.n_iter_ = n_iter
        self.converged_ = converged
        self.problem_: DualProblem = problem
        self._output_train = problem.output_map(A, K_theta)
        return self

    def predict(
        self,
        X: torch.Tensor,
        thetas: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict output functions.

        Args:
            X: New inputs.
            thetas: Locations where to evaluate the predicted functions.
                Defaults to the training locations.

        Returns:
            Tensor of shape (n_new, m_new).
        """
        if not hasattr(self, "coef_"):
            raise RuntimeError("Call fit before predict.")
        K_x_new = self.kernel_x(X, self.X_train_)
        if thetas is None:
            C = self._output_train
        else:
            K_theta_new = self.kernel_theta(self.thetas_, thetas)
            C = self.problem_.output_map(self.coef_, K_theta_new)
        return K_x_new @ C

    @property
    def sparsity_(self) -> float:
        """Fraction of zero dual coefficients (see Section 4)."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("Call fit first.")
        return (self.coef_ == 0).double().mean().item()

    def __repr__(self) -> str:
        return (
            f"FunctionalOutputRegressor(loss={self.loss!r}, "
            f"lbda={self.lbda}, representation={self.representation!r})"
        )
