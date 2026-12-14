"""A small family of from-scratch forecasters, each implementing the
same `fit(history) -> self` / `forecast(h) -> [h values]` interface so
the backtest harness can swap between them. The AR model is fit by
closed-form OLS on lagged values (normal equations) and verified in
tests to recover a known AR(1) coefficient; Holt-Winters is the
textbook triple-exponential-smoothing recursion, implemented directly
(no statsmodels).
"""


class NaiveForecaster:
    """Repeats the last observed value."""

    def fit(self, history):
        self.last = history[-1]
        return self

    def forecast(self, h):
        return [self.last] * h


class SeasonalNaiveForecaster:
    """Repeats the value from the same phase one season ago."""

    def __init__(self, period):
        self.period = period

    def fit(self, history):
        self.history = list(history)
        return self

    def forecast(self, h):
        n = len(self.history)
        return [self.history[n - self.period + (i % self.period)] for i in range(h)]


class ExponentialSmoothingForecaster:
    """Simple exponential smoothing (level only, no trend/seasonality)."""

    def __init__(self, alpha=0.3):
        self.alpha = alpha

    def fit(self, history):
        level = history[0]
        for x in history[1:]:
            level = self.alpha * x + (1 - self.alpha) * level
        self.level = level
        return self

    def forecast(self, h):
        return [self.level] * h


class HoltWintersForecaster:
    """Additive Holt-Winters: level + trend + seasonal, each updated by
    the standard exponential-smoothing recursion:
      level_t   = alpha*(y_t - seasonal_{t-period}) + (1-alpha)*(level_{t-1}+trend_{t-1})
      trend_t   = beta*(level_t - level_{t-1}) + (1-beta)*trend_{t-1}
      seasonal_t= gamma*(y_t - level_t) + (1-gamma)*seasonal_{t-period}
    """

    def __init__(self, period, alpha=0.3, beta=0.1, gamma=0.3):
        self.period = period
        self.alpha, self.beta, self.gamma = alpha, beta, gamma

    def fit(self, history):
        p = self.period
        if len(history) < 2 * p:
            raise ValueError("need at least two full periods to fit Holt-Winters")
        # initialize from the decomposition of the first two periods
        from .decomposition import decompose
        d = decompose(history[:2 * p] if len(history) >= 2 * p else history, p)
        seasonal = list(d["seasonal_index"])
        level = sum(history[:p]) / p
        trend = (sum(history[p:2 * p]) / p - level) / p

        levels, trends = [level], [trend]
        seasonals = list(seasonal)
        for t, y in enumerate(history):
            s_prev = seasonals[t]
            new_level = self.alpha * (y - s_prev) + (1 - self.alpha) * (levels[-1] + trends[-1])
            new_trend = self.beta * (new_level - levels[-1]) + (1 - self.beta) * trends[-1]
            new_seasonal = self.gamma * (y - new_level) + (1 - self.gamma) * s_prev
            levels.append(new_level)
            trends.append(new_trend)
            seasonals.append(new_seasonal)
        self.level, self.trend = levels[-1], trends[-1]
        self.seasonals = seasonals[-p:]
        return self

    def forecast(self, h):
        return [
            self.level + (i + 1) * self.trend + self.seasonals[i % self.period]
            for i in range(h)
        ]


class ARForecaster:
    """AR(p) with first-differencing of order d (an "ARI(p, d)" model --
    no moving-average term; see README Limitations for why). Fit by OLS
    normal equations on the (differenced) lagged design matrix.
    """

    def __init__(self, p=2, d=1):
        self.p = p
        self.d = d

    def _difference(self, series, d):
        out = list(series)
        for _ in range(d):
            out = [out[i] - out[i - 1] for i in range(1, len(out))]
        return out

    def _undifference(self, forecasted_diffs, last_values, d):
        # integrate back up, one order at a time, using the last `d`
        # original-scale tail values retained before differencing
        values = list(forecasted_diffs)
        tail = list(last_values)
        for _ in range(d):
            base = tail.pop()
            restored = []
            cur = base
            for v in values:
                cur = cur + v
                restored.append(cur)
            values = restored
        return values

    def fit(self, history):
        self.history = list(history)
        diffed = self._difference(history, self.d)
        p = self.p
        X, y = [], []
        for i in range(p, len(diffed)):
            X.append(diffed[i - p:i])
            y.append(diffed[i])
        import numpy as np
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        design = np.hstack([np.ones((X.shape[0], 1)), X])
        coef = np.linalg.solve(design.T @ design + 1e-8 * np.eye(design.shape[1]), design.T @ y)
        self.intercept = float(coef[0])
        self.coef = [float(c) for c in coef[1:]]
        self.last_diffed_window = diffed[-p:]
        # keep the original-scale tail needed to undo differencing
        self._orig_tail = []
        cur = list(history)
        for _ in range(self.d):
            self._orig_tail.append(cur[-1])
            cur = [cur[i] - cur[i - 1] for i in range(1, len(cur))]
        return self

    def forecast(self, h):
        window = list(self.last_diffed_window)
        diffs = []
        for _ in range(h):
            pred = self.intercept + sum(c * x for c, x in zip(self.coef, window))
            diffs.append(pred)
            window = window[1:] + [pred]
        return self._undifference(diffs, self._orig_tail, self.d)


FORECASTER_REGISTRY = {
    "naive": lambda period: NaiveForecaster(),
    "seasonal_naive": lambda period: SeasonalNaiveForecaster(period),
    "exp_smoothing": lambda period: ExponentialSmoothingForecaster(alpha=0.3),
    "holt_winters": lambda period: HoltWintersForecaster(period),
    "ar": lambda period: ARForecaster(p=2, d=1),
}
