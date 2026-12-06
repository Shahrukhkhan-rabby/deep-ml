import numpy as np


def r_squared(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mean_y = np.mean(y_true)
    ssr = np.sum((y_true - y_pred) ** 2)
    sst = np.sum((y_true - mean_y) ** 2)

    if sst == 0:
        return 1.0 if ssr == 0 else 0.0

    return float(1 - (ssr / sst))