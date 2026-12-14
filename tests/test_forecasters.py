from horizon.dataset import generate_ar1_series, generate_series
from horizon.forecasters import (
    ARForecaster, ExponentialSmoothingForecaster, HoltWintersForecaster,
    NaiveForecaster, SeasonalNaiveForecaster,
)


def test_naive_repeats_last_value():
    m = NaiveForecaster().fit([1.0, 2.0, 5.0])
    assert m.forecast(3) == [5.0, 5.0, 5.0]


def test_seasonal_naive_repeats_last_season():
    history = [1.0, 2.0, 3.0, 4.0] * 3
    m = SeasonalNaiveForecaster(period=4).fit(history)
    assert m.forecast(4) == [1.0, 2.0, 3.0, 4.0]


def test_exponential_smoothing_converges_toward_constant_series():
    m = ExponentialSmoothingForecaster(alpha=0.5).fit([10.0] * 20)
    assert abs(m.forecast(1)[0] - 10.0) < 1e-6


def test_ar1_recovers_known_coefficient():
    true_phi = 0.7
    series = generate_ar1_series(n=3000, phi=true_phi, c=0.0, noise_std=1.0, seed=2)
    m = ARForecaster(p=1, d=0).fit(series)
    assert abs(m.coef[0] - true_phi) < 0.05


def test_ar_forecast_runs_and_returns_correct_length():
    series = generate_ar1_series(n=100, phi=0.5, seed=1)
    m = ARForecaster(p=2, d=1).fit(series)
    out = m.forecast(5)
    assert len(out) == 5
    assert all(isinstance(x, float) for x in out)


def test_holt_winters_outperforms_naive_on_seasonal_data():
    values, comps = generate_series(n=72, period=12, noise_std=0.5, seed=4)
    train, test = values[:60], values[60:]

    hw = HoltWintersForecaster(period=12).fit(train)
    hw_fc = hw.forecast(len(test))
    hw_mae = sum(abs(a - b) for a, b in zip(hw_fc, test)) / len(test)

    naive = NaiveForecaster().fit(train)
    naive_fc = naive.forecast(len(test))
    naive_mae = sum(abs(a - b) for a, b in zip(naive_fc, test)) / len(test)

    assert hw_mae < naive_mae


def test_holt_winters_requires_two_full_periods():
    import pytest
    with pytest.raises(ValueError):
        HoltWintersForecaster(period=12).fit([1.0] * 10)
