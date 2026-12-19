def calculate_f1_score(y_true, y_pred):
    """
    Calculate the F1 score based on true and predicted labels.

    Args:
        y_true (list): True labels (ground truth).
        y_pred (list): Predicted labels.

    Returns:
        float: The F1 score rounded to three decimal places.
    """
    tp = fp = fn = 0

    for t, p in zip(y_true, y_pred):
        if p == 1 and t == 1:
            tp += 1
        elif p == 1 and t == 0:
            fp += 1
        elif p == 0 and t == 1:
            fn += 1

    if (tp + fp) == 0 or (tp + fn) == 0:
        return 0.0

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)

    if (precision + recall) == 0:
        return 0.0

    f1 = (2 * precision * recall) / (precision + recall)
    return round(f1, 3)
