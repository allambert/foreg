"""Tests for the evaluation metrics."""

import math

import torch

from foreg.metrics import mse, nmse


def test_mse_and_nmse_values():
    Y_true = torch.ones(2, 4, dtype=torch.float64)
    Y_pred = torch.zeros(2, 4, dtype=torch.float64)
    Y_pred[1] = 3.0
    # Row sums of squared errors: 4 and 16.
    assert mse(Y_true, Y_pred) == 10.0
    assert nmse(Y_true, Y_pred) == 2.5


def test_missing_observations_are_ignored():
    Y_true = torch.ones(2, 4, dtype=torch.float64)
    Y_true[0, :2] = math.nan
    Y_pred = torch.zeros(2, 4, dtype=torch.float64)
    assert mse(Y_true, Y_pred) == (2.0 + 4.0) / 2


def test_nan_predictions_propagate():
    Y_true = torch.ones(2, 4, dtype=torch.float64)
    Y_pred = torch.zeros(2, 4, dtype=torch.float64)
    Y_pred[0, 0] = math.nan
    assert math.isnan(mse(Y_true, Y_pred))
