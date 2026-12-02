import numpy as np


def compressed_row_sparse_matrix(dense_matrix):
    """
    Convert a dense matrix to its Compressed Row Sparse (CSR) representation.

    :param dense_matrix: 2D list representing a dense matrix
    :return: A tuple containing (values array, column indices array, row pointer array)
    """
    if not dense_matrix or not dense_matrix[0]:
        return [], [], [0]

    vals = []
    col_idx = []
    row_ptr = [0]

    for row in dense_matrix:
        for col_index, value in enumerate(row):
            if value != 0:
                vals.append(value)
                col_idx.append(col_index)
        row_ptr.append(len(vals))

    return vals, col_idx, row_ptr