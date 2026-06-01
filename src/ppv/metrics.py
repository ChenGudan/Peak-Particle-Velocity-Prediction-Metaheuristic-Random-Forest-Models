from __future__ import annotations


import math

import numpy as np

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def mape(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)

    y_pred = np.asarray(y_pred, dtype=float)

    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-12))) * 100.0)


def regression_metrics(y_true, y_pred):

    return {

        "R2": float(r2_score(y_true, y_pred)),

        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),

        "MAE": float(mean_absolute_error(y_true, y_pred)),

        "MAPE": mape(y_true, y_pred),

    }
