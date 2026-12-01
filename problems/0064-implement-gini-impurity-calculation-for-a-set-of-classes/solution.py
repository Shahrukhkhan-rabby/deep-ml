import numpy as np

def gini_impurity(y):
    """
    Calculate Gini Impurity for a list of class labels.

    :param y: List or array of class labels
    :return: Gini Impurity rounded to three decimal places
    """
    y = np.asarray(y)
    if y.size == 0:
        return 0.0

    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / y.size
    val = 1.0 - np.sum(probabilities ** 2)

    return round(float(val), 3)