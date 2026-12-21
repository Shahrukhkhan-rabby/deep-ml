import math

PI = 3.14159


def power_grid_forecast(consumption_data):
    n = len(consumption_data)
    days = list(range(1, n + 1))

    # 1) Subtract the daily fluctuation from each data point.
    detrended = [
        val - 10 * math.sin(2 * PI * day / 10)
        for day, val in zip(days, consumption_data)
    ]

    # 2) Perform ordinary least squares linear regression on the detrended data.
    mean_x = sum(days) / n
    mean_y = sum(detrended) / n

    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(days, detrended))
    denominator = sum((x - mean_x) ** 2 for x in days)

    slope = numerator / denominator
    intercept = mean_y - slope * mean_x

    # 3) Predict day 15's base consumption.
    base_day_15 = slope * 15 + intercept

    # 4) Add the day 15 fluctuation back.
    fluctuation_day_15 = 10 * math.sin(2 * PI * 15 / 10)
    prediction_day_15 = base_day_15 + fluctuation_day_15

    # 5) Round, then add a 5% safety margin (rounded up).
    rounded_prediction = round(prediction_day_15)
    final_forecast = math.ceil(rounded_prediction * 1.05)

    # 6) Return the final integer.
    return int(final_forecast)
