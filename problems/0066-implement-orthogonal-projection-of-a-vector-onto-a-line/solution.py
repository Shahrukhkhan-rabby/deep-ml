def orthogonal_projection(v, L):
    """
    Compute the orthogonal projection of vector v onto line L.

    :param v: The vector to be projected
    :param L: The line vector defining the direction of projection
    :return: List representing the projection of v onto L
    """
    dot_v_L = sum(a * b for a, b in zip(v, L))
    dot_L_L = sum(b * b for b in L)

    if dot_L_L == 0:
        return [0.0 for _ in v]

    scalar = dot_v_L / dot_L_L
    return [round(scalar * b, 3) for b in L]