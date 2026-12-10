import numpy as np


def cosine_similarity(v1, v2):
    """
    Calculate the cosine_similarity of two vectors.
    Args:
        v1 (numpy.ndarray): 1D array representing the first vector.
        v2 (numpy.ndarray): 1D array representing the second vector.
    Returns:
        float: The cosine_similarity of the two vectors.
    """
    if v1.shape != v2.shape:
        raise ValueError("Input vectors must have the same shape.")

    if v1.size == 0:
        raise ValueError("Input vectors cannot be empty.")

    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)

    if norm_v1 == 0 or norm_v2 == 0:
        raise ValueError("Input vectors cannot have zero magnitude.")

    return float(dot_product / (norm_v1 * norm_v2))
