"""foreg: functional output regression with convoluted losses.

Implementation of Lambert, Bouche, Szabo and d'Alche-Buc, "Functional Output
Regression with Infimal Convolution: Exploring the Huber and
epsilon-insensitive Losses", ICML 2022.
"""

from foreg.losses import EpsilonInsensitive, Huber, Loss, Square

__all__ = [
    "EpsilonInsensitive",
    "Huber",
    "Loss",
    "Square",
]
