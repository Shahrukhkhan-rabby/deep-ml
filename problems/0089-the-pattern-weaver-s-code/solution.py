import numpy as np


def softmax(values):
    arr = np.asarray(values, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def pattern_weaver(n, crystal_values, dimension):
    v = np.asarray(crystal_values, dtype=np.float64)
    scores = np.outer(v, v) / dimension
    attn_weights = softmax(scores)
    outputs = attn_weights @ v
    return [round(float(val), 4) for val in outputs]
