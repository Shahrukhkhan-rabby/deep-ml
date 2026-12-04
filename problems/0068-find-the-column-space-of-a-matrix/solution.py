import numpy as np


def matrix_image(A):
    arr = np.asarray(A, dtype=float)
    if arr.ndim != 2 or arr.size == 0:
        return arr

    n, m = arr.shape
    work = arr.copy()
    tol = 1e-10 * max(n, m) * (np.max(np.abs(work)) if np.any(work) else 1.0)

    pivot_cols = []
    r = 0

    for c in range(m):
        if r >= n:
            break

        # Partial pivot: find largest magnitude entry in column c from row r down
        pivot_row = r + int(np.argmax(np.abs(work[r:, c])))
        if abs(work[pivot_row, c]) <= tol:
            continue

        if pivot_row != r:
            work[[r, pivot_row]] = work[[pivot_row, r]]

        # Eliminate entries below the pivot
        for i in range(r + 1, n):
            factor = work[i, c] / work[r, c]
            if abs(factor) > tol:
                work[i, c:] -= factor * work[r, c:]
                work[i, c] = 0.0

        pivot_cols.append(c)
        r += 1

    return np.asarray(A)[:, pivot_cols]