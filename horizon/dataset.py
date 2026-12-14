"""Synthetic time series with a KNOWN ground truth -- trend, seasonal
component, noise, and an optional injected regime change -- so forecast
error and anomaly-detection hits can be checked against what's actually
there, not just eyeballed.
"""
import random


def generate_series(n=120, period=12, trend_slope=0.05, seasonal_amplitude=10.0,
                     base=100.0, noise_std=1.0, regime_change_at=None,
                     regime_change_shift=25.0, seed=0):
    """Returns (values, components) where components has the noiseless
    trend/seasonal/level ground truth per index, and the regime-change
    index actually injected (or None).
    """
    rng = random.Random(seed)
    values = []
    trend_component = []
    seasonal_component = []
    for t in range(n):
        level = base + trend_slope * t
        seasonal = seasonal_amplitude * _seasonal_shape(t % period, period)
        shift = regime_change_shift if (regime_change_at is not None and t >= regime_change_at) else 0.0
        trend_component.append(level + shift)
        seasonal_component.append(seasonal)
        values.append(level + shift + seasonal + rng.gauss(0, noise_std))
    return values, {
        "trend": trend_component, "seasonal": seasonal_component,
        "regime_change_at": regime_change_at, "period": period,
    }


def _seasonal_shape(phase, period):
    """A fixed, deterministic seasonal shape (not a pure sine, so it's
    not trivially reproducible by a single Fourier term) scaled to
    roughly [-1, 1] and summing to ~0 across one full period.
    """
    import math
    return math.sin(2 * math.pi * phase / period) + 0.3 * math.sin(4 * math.pi * phase / period)


def generate_ar1_series(n=200, phi=0.7, c=0.0, noise_std=1.0, seed=1):
    """A known AR(1) process x_t = c + phi * x_{t-1} + e_t, for
    recovering `phi` as a parameter-recovery check on the AR fitter.
    """
    rng = random.Random(seed)
    xs = [0.0]
    for _ in range(n - 1):
        xs.append(c + phi * xs[-1] + rng.gauss(0, noise_std))
    return xs
