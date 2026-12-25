"""Evaluation metrics (Section 5 of the paper)."""

import torch


def mse(Y_true: torch.Tensor, Y_pred: torch.Tensor) -> float:
    """``1/n sum_i sum_j (y_i(theta_j) - y_hat_i(theta_j))^2``.

    Missing observations, marked as NaN in ``Y_true``, are left out of the
    inner sum. NaN in ``Y_pred`` propagates to the result.
    """
    observed = ~torch.isnan(Y_true)
    sq = torch.where(observed, (Y_true - Y_pred) ** 2, 0.0)
    return sq.sum(dim=-1).mean().item()


def nmse(Y_true: torch.Tensor, Y_pred: torch.Tensor) -> float:
    """MSE divided by the number of locations ``m``.

    Meant for fully observed outputs, where every function has ``m``
    observations.
    """
    return mse(Y_true, Y_pred) / Y_true.shape[-1]
