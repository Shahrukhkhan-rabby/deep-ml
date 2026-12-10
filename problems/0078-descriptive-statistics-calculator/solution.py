from collections import Counter
import numpy as np


def descriptive_statistics(data: list | np.ndarray) -> dict:
    """
    Calculate various descriptive statistics metrics for a given dataset.

    Args:
        data: List or numpy array of numerical values

    Returns:
        Dictionary containing mean, median, mode, variance, standard deviation,
        percentiles (25th, 50th, 75th), and interquartile range (IQR)
    """
    arr = np.asarray(data, dtype=float)

    mean = float(np.mean(arr))
    median = float(np.median(arr))

    # Count frequencies and break ties by selecting the smallest value
    counts = Counter(data)
    max_freq = max(counts.values())
    mode = int(min(val for val, freq in counts.items() if freq == max_freq))

    # Population variance (ddof=0) and standard deviation
    variance = float(np.var(arr, ddof=0))
    std_dev = float(np.std(arr, ddof=0))

    # Percentiles using default linear interpolation
    p25, p50, p75 = np.percentile(arr, [25, 50, 75])
    p25 = float(p25)
    p50 = float(p50)
    p75 = float(p75)
    iqr = float(p75 - p25)

    return {
        "mean": mean,
        "median": median,
        "mode": mode,
        "variance": variance,
        "standard_deviation": std_dev,
        "25th_percentile": p25,
        "50th_percentile": p50,
        "75th_percentile": p75,
        "interquartile_range": iqr,
    }
