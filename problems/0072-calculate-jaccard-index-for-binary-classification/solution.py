import numpy as np


def jaccard_index(y_true, y_pred):
    y_true = np.asarray(y_true) == 1
    y_pred = np.asarray(y_pred) == 1

    intersection = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()

    if union == 0:
        return 0.0

    result = intersection / union
    return round(float(result), 3)