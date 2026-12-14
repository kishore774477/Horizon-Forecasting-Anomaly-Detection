"""Walk-forward backtesting: at each test point, fit on everything
strictly BEFORE it and forecast just that one step -- never on data
from the future relative to the point being predicted.

Also the classic textbook mistake, made precise and measurable: fit a
model ONCE on the entire series (future included), then read its
IN-SAMPLE residuals as if they were a legitimate measure of forecast
accuracy. This always understates the true error, and -- like any
overfitting story -- the gap grows with model complexity, which this
measures directly by sweeping the AR order.
"""
from .forecasters import ARForecaster


def walk_forward_backtest(series, forecaster_factory, min_train_size, horizon=1):
    """One-step-ahead walk-forward backtest. Returns per-test-point
    records: {index, actual, forecast, error}. `forecaster_factory` is
    a zero-arg callable returning a fresh, unfit forecaster instance.
    """
    records = []
    n = len(series)
    for t in range(min_train_size, n):
        train = series[:t]
        model = forecaster_factory().fit(train)
        pred = model.forecast(horizon)[0]
        actual = series[t]
        records.append({"index": t, "actual": actual, "forecast": pred, "error": actual - pred})
    return records


def _mae(errors):
    return sum(abs(e) for e in errors) / len(errors)


def in_sample_ar_errors(series, p, d):
    """Fits AR(p, d) ONCE on the whole series, then returns its
    residuals evaluated on that same series -- the "I checked my
    training error" mistake, isolated and measurable.
    """
    model = ARForecaster(p=p, d=d).fit(series)
    diffed = model._difference(series, d)
    errors = []
    for i in range(p, len(diffed)):
        window = diffed[i - p:i]
        pred_diff = model.intercept + sum(c * x for c, x in zip(model.coef, window))
        errors.append(diffed[i] - pred_diff)
    return errors


def leakage_vs_honest_sweep(series, min_train_size, orders=(2, 4, 6, 8, 10), d=1):
    """For each AR order p: the in-sample (leaked) MAE vs. the honest
    walk-forward MAE, both measuring the exact same one-step-ahead
    prediction task on the differenced scale. The in-sample number
    always looks better, and increasingly so as p grows -- more
    parameters give the model more room to fit noise it has already
    seen, not more genuine predictive power.
    """
    results = []
    for p in orders:
        in_errors = in_sample_ar_errors(series, p, d)
        honest = walk_forward_backtest(series, lambda p=p: ARForecaster(p=p, d=d), max(min_train_size, p + 5))
        results.append({
            "p": p,
            "in_sample_mae": _mae(in_errors),
            "honest_mae": _mae([r["error"] for r in honest]),
        })
    return results


def error_summary(records):
    errors = [r["error"] for r in records]
    mae = _mae(errors)
    rmse = (sum(e * e for e in errors) / len(errors)) ** 0.5
    return {"mae": mae, "rmse": rmse, "n": len(errors)}
