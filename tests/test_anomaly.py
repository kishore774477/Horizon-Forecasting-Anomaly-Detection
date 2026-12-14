from horizon.anomaly import cusum, rolling_zscore
from horizon.backtest import walk_forward_backtest
from horizon.dataset import generate_series
from horizon.forecasters import HoltWintersForecaster


def _walk_forward_residuals(regime_change_at=90, seed=3):
    values, comps = generate_series(
        n=120, period=12, noise_std=1.0,
        regime_change_at=regime_change_at, regime_change_shift=25.0, seed=seed,
    )
    records = walk_forward_backtest(values, lambda: HoltWintersForecaster(12), min_train_size=24)
    residuals = [r["error"] for r in records]
    indices = [r["index"] for r in records]
    return residuals, indices


def test_cusum_detects_regime_change_at_the_injected_index():
    residuals, indices = _walk_forward_residuals(regime_change_at=90, seed=3)
    result = cusum(residuals)
    assert result["first_alarm_index"] is not None
    alarm_series_index = indices[result["first_alarm_index"]]
    assert abs(alarm_series_index - 90) <= 2


def test_cusum_no_alarm_on_a_stable_series():
    values, comps = generate_series(n=120, period=12, noise_std=1.0, seed=7)  # no regime change
    records = walk_forward_backtest(values, lambda: HoltWintersForecaster(12), min_train_size=24)
    residuals = [r["error"] for r in records]
    result = cusum(residuals)
    assert result["first_alarm_index"] is None


def test_rolling_zscore_flags_a_large_injected_spike():
    residuals = [0.1 * ((-1) ** i) for i in range(50)]
    residuals[30] = 20.0  # an obvious spike
    result = rolling_zscore(residuals, window=10, threshold=3.0)
    assert result["flags"][30] is True


def test_rolling_zscore_warmup_period_never_flags():
    residuals = [0.0, 0.0] + [100.0] * 3
    result = rolling_zscore(residuals, window=10, threshold=3.0)
    assert result["flags"][0] is False
    assert result["flags"][1] is False
