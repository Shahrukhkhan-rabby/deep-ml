def calculate_brightness(img):
    # Check outer matrix and first row
    if not img or not isinstance(img, list):
        return -1

    expected_cols = len(img[0])
    if expected_cols == 0:
        return -1

    total = 0
    count = 0

    for row in img:
        if not isinstance(row, (list, tuple)) or len(row) != expected_cols:
            return -1

        for pixel in row:
            # Exclude booleans even though bool subclasses int in Python
            if isinstance(pixel, bool) or not isinstance(pixel, (int, float)):
                return -1
            if pixel < 0 or pixel > 255:
                return -1

            total += pixel
            count += 1

    if count == 0:
        return -1

    return round(total / count, 2)