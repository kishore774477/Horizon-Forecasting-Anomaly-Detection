"""Classical additive seasonal decomposition, from scratch: a centered
moving-average trend, detrended seasonal indices averaged across cycles
(then normalized to sum to zero), and whatever's left over as the
residual. Verified in tests on a zero-noise synthetic series, where
decomposition must recover the exact trend and seasonal components.
"""


def _centered_moving_average(series, period):
    """A centered moving average of window `period`. For even periods,
    this is the standard "2xN" trick: average of two offset N-windows.
    Returns a list the same length as `series`, with None at the edges
    where the window doesn't fit.
    """
    n = len(series)
    result = [None] * n
    half = period // 2
    if period % 2 == 1:
        for i in range(half, n - half):
            result[i] = sum(series[i - half:i + half + 1]) / period
    else:
        for i in range(half, n - half):
            window = series[i - half:i + half]
            avg1 = sum(window) / period
            window2 = series[i - half + 1:i + half + 1]
            avg2 = sum(window2) / period
            result[i] = (avg1 + avg2) / 2
    return result


def decompose(series, period):
    if len(series) < 2 * period:
        raise ValueError("need at least two full periods to decompose")
    trend = _centered_moving_average(series, period)
    detrended = [s - t if t is not None else None for s, t in zip(series, trend)]

    seasonal_sums = [0.0] * period
    seasonal_counts = [0] * period
    for i, d in enumerate(detrended):
        if d is not None:
            phase = i % period
            seasonal_sums[phase] += d
            seasonal_counts[phase] += 1
    seasonal_index = [
        seasonal_sums[p] / seasonal_counts[p] if seasonal_counts[p] else 0.0
        for p in range(period)
    ]
    mean_index = sum(seasonal_index) / period
    seasonal_index = [s - mean_index for s in seasonal_index]  # normalize to sum ~0

    seasonal = [seasonal_index[i % period] for i in range(len(series))]
    residual = [
        s - t - se if t is not None else None
        for s, t, se in zip(series, trend, seasonal)
    ]
    return {"trend": trend, "seasonal": seasonal, "residual": residual, "seasonal_index": seasonal_index}
