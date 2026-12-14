"""Builds every number shown in the dashboard and the README from an
actual run of the engines in this package.
"""
from .anomaly import cusum, rolling_zscore
from .backtest import error_summary, leakage_vs_honest_sweep, walk_forward_backtest
from .dataset import generate_ar1_series, generate_series
from .decomposition import decompose
from .forecasters import FORECASTER_REGISTRY

_CACHE = {}

PERIOD = 12
SERIES_LEN = 120
REGIME_CHANGE_AT = 90
REGIME_CHANGE_SHIFT = 25.0


def decomposition_demo():
    key = "decomposition"
    if key not in _CACHE:
        clean, comps = generate_series(n=60, period=PERIOD, noise_std=0.0, seed=0)
        d_clean = decompose(clean, PERIOD)
        mid_errors = [
            abs(d_clean["trend"][i] - comps["trend"][i])
            for i in range(PERIOD, len(clean) - PERIOD) if d_clean["trend"][i] is not None
        ]
        noisy, noisy_comps = generate_series(n=SERIES_LEN, period=PERIOD, noise_std=1.0, seed=1)
        d_noisy = decompose(noisy, PERIOD)
        _CACHE[key] = {
            "max_trend_recovery_error_noiseless": max(mid_errors),
            "series": noisy, "trend": d_noisy["trend"], "seasonal": d_noisy["seasonal"],
            "residual": d_noisy["residual"], "seasonal_index": d_noisy["seasonal_index"],
        }
    return _CACHE[key]


def ar_parameter_recovery_demo():
    key = "ar_recovery"
    if key not in _CACHE:
        true_phi = 0.7
        series = generate_ar1_series(n=3000, phi=true_phi, c=0.0, noise_std=1.0, seed=2)
        from .forecasters import ARForecaster
        model = ARForecaster(p=1, d=0).fit(series)
        _CACHE[key] = {"true_phi": true_phi, "recovered_phi": model.coef[0], "recovered_intercept": model.intercept}
    return _CACHE[key]


def forecaster_comparison_demo(seed=5):
    key = ("forecaster_comparison", seed)
    if key not in _CACHE:
        values, comps = generate_series(n=SERIES_LEN, period=PERIOD, noise_std=1.0, seed=seed)
        min_train = 3 * PERIOD
        results = {}
        for name, factory in FORECASTER_REGISTRY.items():
            records = walk_forward_backtest(values, lambda factory=factory: factory(PERIOD), min_train)
            results[name] = error_summary(records)
        _CACHE[key] = {"series_len": SERIES_LEN, "period": PERIOD, "min_train": min_train, "results": results}
    return _CACHE[key]


def leakage_demo(seed=3):
    key = ("leakage", seed)
    if key not in _CACHE:
        values, comps = generate_series(
            n=SERIES_LEN, period=PERIOD, noise_std=1.0,
            regime_change_at=REGIME_CHANGE_AT, regime_change_shift=REGIME_CHANGE_SHIFT, seed=seed,
        )
        sweep = leakage_vs_honest_sweep(values, min_train_size=24, orders=(2, 4, 6, 8, 10), d=1)
        _CACHE[key] = {"sweep": sweep}
    return _CACHE[key]


def anomaly_demo(seed=3):
    key = ("anomaly", seed)
    if key not in _CACHE:
        values, comps = generate_series(
            n=SERIES_LEN, period=PERIOD, noise_std=1.0,
            regime_change_at=REGIME_CHANGE_AT, regime_change_shift=REGIME_CHANGE_SHIFT, seed=seed,
        )
        min_train = 24
        records = walk_forward_backtest(values, lambda: FORECASTER_REGISTRY["holt_winters"](PERIOD), min_train)
        residuals = [r["error"] for r in records]
        indices = [r["index"] for r in records]

        z = rolling_zscore(residuals, window=10, threshold=3.0)
        c = cusum(residuals)
        flagged_zscore = [indices[i] for i, f in enumerate(z["flags"]) if f]
        cusum_alarm_index = indices[c["first_alarm_index"]] if c["first_alarm_index"] is not None else None

        _CACHE[key] = {
            "series": values, "regime_change_at": REGIME_CHANGE_AT,
            "indices": indices, "residuals": residuals,
            "zscore_scores": z["scores"], "zscore_flagged_indices": flagged_zscore,
            "cusum_pos": c["pos"], "cusum_neg": c["neg"], "cusum_h": c["h"],
            "cusum_first_alarm_index": cusum_alarm_index,
        }
    return _CACHE[key]


def run_all():
    return {
        "decomposition": decomposition_demo(),
        "ar_recovery": ar_parameter_recovery_demo(),
        "forecasters": forecaster_comparison_demo(),
        "leakage": leakage_demo(),
        "anomaly": anomaly_demo(),
    }
