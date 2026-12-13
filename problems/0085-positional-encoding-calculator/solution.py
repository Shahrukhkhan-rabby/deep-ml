import numpy as np

def pos_encoding(position: int, d_model: int):
    # 1. Edge-case validation
    if position <= 0 or d_model <= 0:
        return -1

    # 2. Create position (position, 1) and dimension (1, d_model) index grids
    pos = np.arange(position)[:, np.newaxis]
    i = np.arange(d_model)[np.newaxis, :]

    # 3. Calculate angles: pos / 10000^(2k / d_model)
    # (i // 2) * 2 pairs even and odd indices so they share the same frequency
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    angles = pos * angle_rates

    # 4. Apply sin to even indices (0, 2, 4...) and cos to odd indices (1, 3, 5...)
    pos_encoding = np.zeros_like(angles)
    pos_encoding[:, 0::2] = np.sin(angles[:, 0::2])
    pos_encoding[:, 1::2] = np.cos(angles[:, 1::2])

    # 5. Cast to float16
    pos_encoding = np.float16(pos_encoding)
    return pos_encoding
