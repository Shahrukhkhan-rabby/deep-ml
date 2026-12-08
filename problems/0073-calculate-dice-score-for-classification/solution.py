import numpy as np


def dice_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if np.sum(y_true == 1) == 0 or np.sum(y_pred == 1) == 0:
        return 0.0

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    res = (2 * tp) / (2 * tp + fp + fn)
    return round(float(res), 3)