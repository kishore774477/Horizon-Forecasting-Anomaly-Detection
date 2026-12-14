"""Residual-based anomaly detection over one-step-ahead forecast
errors: a rolling z-score flag, and Page's CUSUM for detecting a
sustained shift (a regime change) rather than a single spike.
"""


def rolling_zscore(residuals, window=10, threshold=3.0):
    flags = []
    scores = []
    for i in range(len(residuals)):
        lo = max(0, i - window)
        hist = residuals[lo:i]
        if len(hist) < 3:
            scores.append(0.0)
            flags.append(False)
            continue
        mean = sum(hist) / len(hist)
        var = sum((x - mean) ** 2 for x in hist) / len(hist)
        std = var ** 0.5
        z = (residuals[i] - mean) / std if std > 1e-9 else 0.0
        scores.append(z)
        flags.append(abs(z) > threshold)
    return {"scores": scores, "flags": flags}


def cusum(residuals, k=None, h=None):
    """Page's CUSUM on a (roughly zero-mean) residual series. `k` is
    the allowance (slack) and `h` the decision threshold; both default
    to a multiple of the residuals' own standard deviation if not given.
    Returns the positive/negative cumulative sums and the first index
    (if any) where either exceeds `h`.
    """
    n = len(residuals)
    mean = sum(residuals) / n
    std = (sum((x - mean) ** 2 for x in residuals) / n) ** 0.5
    if k is None:
        k = 0.5 * std
    if h is None:
        h = 5.0 * std

    pos, neg = [0.0], [0.0]
    flags = [False]
    first_alarm = None
    for i, x in enumerate(residuals):
        d = x - mean
        pos.append(max(0.0, pos[-1] + d - k))
        neg.append(min(0.0, neg[-1] + d + k))
        alarmed = pos[-1] > h or neg[-1] < -h
        flags.append(alarmed)
        if alarmed and first_alarm is None:
            first_alarm = i
    return {"pos": pos[1:], "neg": neg[1:], "flags": flags[1:], "first_alarm_index": first_alarm, "k": k, "h": h}
