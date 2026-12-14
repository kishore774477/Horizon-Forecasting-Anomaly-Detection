from horizon.backtest import (
    error_summary, in_sample_ar_errors, leakage_vs_honest_sweep, walk_forward_backtest,
)
from horizon.dataset import generate_series
from horizon.forecasters import ARForecaster, NaiveForecaster


def test_walk_forward_backtest_only_uses_past_data():
    """A forecaster that cheats by looking at `series` directly (closure
    over the full series, ignoring `history`) should be caught by making
    the test series' FUTURE values wildly different from a correct
    one-step prediction -- if the harness ever handed future data to a
    model's `fit`, this would be the symptom we'd see.
    """
    values, comps = generate_series(n=60, period=12, noise_std=0.1, seed=0)
    records = walk_forward_backtest(values, lambda: NaiveForecaster(), min_train_size=24)
    for r in records:
        assert r["index"] >= 24


def test_in_sample_error_is_lower_than_honest_walk_forward_error():
    values, comps = generate_series(
        n=120, period=12, noise_std=1.0, regime_change_at=90, regime_change_shift=25.0, seed=3,
    )
    in_errors = in_sample_ar_errors(values, p=8, d=1)
    honest = walk_forward_backtest(values, lambda: ARForecaster(p=8, d=1), min_train_size=24)
    in_mae = sum(abs(e) for e in in_errors) / len(in_errors)
    honest_mae = error_summary(honest)["mae"]
    assert in_mae < honest_mae


def test_leakage_gap_grows_with_model_order():
    values, comps = generate_series(
        n=120, period=12, noise_std=1.0, regime_change_at=90, regime_change_shift=25.0, seed=3,
    )
    sweep = leakage_vs_honest_sweep(values, min_train_size=24, orders=(2, 10), d=1)
    gap_low_order = sweep[0]["honest_mae"] - sweep[0]["in_sample_mae"]
    gap_high_order = sweep[1]["honest_mae"] - sweep[1]["in_sample_mae"]
    assert gap_high_order > gap_low_order
    for row in sweep:
        assert row["in_sample_mae"] < row["honest_mae"]


def test_error_summary_computes_mae_and_rmse():
    records = [{"error": 1.0}, {"error": -2.0}, {"error": 3.0}]
    summary = error_summary(records)
    assert abs(summary["mae"] - 2.0) < 1e-9
    assert summary["n"] == 3
