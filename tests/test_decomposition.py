from horizon.dataset import generate_series
from horizon.decomposition import decompose


def test_decomposition_recovers_exact_trend_and_seasonal_with_no_noise():
    values, comps = generate_series(n=60, period=12, trend_slope=0.1,
                                     seasonal_amplitude=10.0, noise_std=0.0, seed=0)
    d = decompose(values, 12)
    for i in range(12, 48):
        assert abs(d["trend"][i] - comps["trend"][i]) < 1e-9
    true_seasonal_by_phase = [comps["seasonal"][p] for p in range(12)]
    for p in range(12):
        assert abs(d["seasonal_index"][p] - true_seasonal_by_phase[p]) < 1e-9


def test_seasonal_index_sums_to_approximately_zero():
    values, comps = generate_series(n=60, period=12, noise_std=0.5, seed=1)
    d = decompose(values, 12)
    assert abs(sum(d["seasonal_index"])) < 1e-6


def test_residual_is_small_relative_to_signal_with_no_noise():
    values, comps = generate_series(n=60, period=12, noise_std=0.0, seed=2)
    d = decompose(values, 12)
    residuals = [r for r in d["residual"] if r is not None]
    assert max(abs(r) for r in residuals) < 1e-6


def test_raises_on_too_short_series():
    import pytest
    with pytest.raises(ValueError):
        decompose([1.0, 2.0, 3.0], 12)
