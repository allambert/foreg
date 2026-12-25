"""foreg: functional output regression with convoluted losses.

Implementation of Lambert, Bouche, Szabo and d'Alche-Buc, "Functional Output
Regression with Infimal Convolution: Exploring the Huber and
epsilon-insensitive Losses", ICML 2022.
"""

from foreg.estimator import FunctionalOutputRegressor
from foreg.losses import EpsilonInsensitive, Huber, Loss, Square
from foreg.representation import Eigen, Representation, Splines
from foreg.solver import ConvergenceWarning

__all__ = [
    "ConvergenceWarning",
    "Eigen",
    "EpsilonInsensitive",
    "FunctionalOutputRegressor",
    "Huber",
    "Loss",
    "Representation",
    "Splines",
    "Square",
]
