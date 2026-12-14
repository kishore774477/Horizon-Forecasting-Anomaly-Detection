# Horizon — Time-Series Forecasting & Anomaly Detection

**Day 33 of 48** — Week 5 of Phase 2 (Classical & Statistical ML Depth). From-scratch seasonal
decomposition, a family of forecasters (naive, seasonal-naive, exponential smoothing, Holt-Winters, and
an AR(p) model), proper walk-forward backtesting, and residual-based anomaly detection — with no
Ollama/Qwen call anywhere in this one, deliberately. See "The AI question" below.

Open: http://127.0.0.1:8420 · API docs: http://127.0.0.1:8420/docs

## What makes it different

| | A typical "forecasting dashboard" demo | Horizon |
|---|---|---|
| Decomposition | Calls `statsmodels.seasonal_decompose` | Centered moving-average trend + detrended seasonal indices, built from scratch, verified to recover the exact trend and seasonal shape on a zero-noise synthetic series |
| Backtesting | Trains once on the full series, reports in-sample fit | A real walk-forward harness: at each test point, fit only on data strictly before it |
| "Don't train on the future" | Asserted as a best practice | **Measured**: fitting once on the whole series and reading off in-sample residuals understates the true error, and the gap *grows with model complexity* — swept across AR orders 2 through 10 |
| Anomaly detection | A single "is this weird" score | Two detectors compared head-to-head on the same residuals — a rolling z-score (point anomalies) and Page's CUSUM (sustained shifts) — against a series with one *known* injected regime change |
| Model correctness | Assumed from "it compiles" | The AR model's OLS fit is checked by recovering a known AR(1) coefficient from 3,000 simulated points |

## What you build (per the plan card)

- `horizon/decomposition.py` — centered moving-average trend extraction, detrended seasonal indices
  (normalized to sum to zero), residual.
- `horizon/forecasters.py` — `NaiveForecaster`, `SeasonalNaiveForecaster`, `ExponentialSmoothingForecaster`,
  `HoltWintersForecaster` (additive, level+trend+seasonal recursion), and `ARForecaster` (AR(p) with
  order-`d` differencing, fit by closed-form OLS normal equations).
- `horizon/backtest.py` — `walk_forward_backtest` (one-step-ahead, past-only fitting at every point) and
  the leakage sweep comparing in-sample vs. honest walk-forward error across AR orders.
- `horizon/anomaly.py` — a rolling z-score detector and Page's CUSUM, both over one-step-ahead residuals.
- `horizon/dataset.py` — a synthetic seasonal series generator with a *known* trend, seasonal shape, and
  an optional injected regime change, plus a known AR(1) generator for parameter-recovery checks.
- `horizon/evaluate.py` — builds every number in the dashboard and this README from an actual run.

## The AI question

Same reasoning as Causal (Day 32) and Lattice (Day 26): every number here — a trend value, a forecast
error, an AR coefficient, a CUSUM alarm index — has one formula-correct answer, verifiable against a
known ground truth. There's no judgment call, ambiguous text, or open-ended generation step for a local
Ollama model or the cloud Qwen endpoint to usefully assist with, so neither is wired in.

## Quickstart

```powershell
start.bat
```
or
```powershell
cd "Horizon-Forecasting-Anomaly-Detection"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```

## Run the tests

```powershell
python -m pytest -q
```
29 tests: decomposition's exact trend/seasonal recovery on noiseless data and its seasonal-index
zero-sum property; every forecaster's basic correctness (naive/seasonal-naive repeat the right value,
exponential smoothing converges on a constant series, Holt-Winters beats naive on seasonal data) plus the
AR(1) coefficient-recovery check; the walk-forward harness's past-only guarantee, the in-sample-vs-honest
leakage gap (and that it grows with AR order), and the error-summary arithmetic; CUSUM's hit on the
injected regime change (and its silence on a stable control series), and the rolling z-score's spike
detection and warmup behavior; and the full API surface.

## What this project found, including the parts that were less clean than hoped

- **Decomposition recovers the exact trend and seasonal shape on noiseless data** — maximum error
  `0.0` (floating-point noise only) for both components, confirming the moving-average/seasonal-index
  math is implemented correctly before ever touching real noisy data.
- **Holt-Winters won the forecaster comparison outright** on a 120-point seasonal series with an
  injected regime change: MAE 1.146, beating seasonal-naive (1.471), AR(2,1) (2.605), plain naive
  (3.759), and simple exponential smoothing (6.318) — the ranking makes sense (the two forecasters that
  explicitly model seasonality come out on top) rather than being asserted.
- **The in-sample-vs-honest leakage gap is real and grows with model complexity, exactly like ordinary
  overfitting**: swept across AR orders 2, 4, 6, 8, and 10, the gap between "fit once on everything and
  check your own training residuals" and genuine walk-forward error widens from 6.1% to 19.9% of the
  honest MAE. This is the cleanest, most textbook-standard way to demonstrate the mistake — no regime
  change needed, since it's really just "training error understates test error," measured directly.
- **Page's CUSUM found the injected regime change at the exact index it was injected at** (index 90),
  while a rolling z-score on the same residuals flagged four points total, only one of which (also index
  90) was the real regime change — the other three were ordinary noise crossing the threshold by chance.
  This matches the textbook reason to prefer CUSUM for *sustained* shifts: a z-score only looks at one
  point at a time, while CUSUM accumulates evidence of a persistent change.
- **The AR(1) fitter recovers the true coefficient almost exactly**: fit on 3,000 points generated from
  `x_t = 0.7 * x_{t-1} + noise`, the closed-form OLS fit recovered `phi = 0.705` and an intercept of
  `-0.006` (true intercept 0) — a direct check that the normal-equations implementation is correct, not
  just that it runs.

## Limitations

- **"Simple ARIMA" is really AR with differencing (an "ARI" model), not full ARIMA.** There's no
  moving-average (MA) term — adding one correctly needs either maximum-likelihood estimation or a Kalman
  filter, well beyond a from-scratch closed-form fit. This is stated plainly rather than calling an
  AR(p,d) model "ARIMA" and hoping nobody checks.
- **Holt-Winters' smoothing parameters (alpha, beta, gamma) are fixed, not optimized.** A real
  deployment would grid-search or numerically optimize them against backtest error; here they're
  reasonable textbook defaults (0.3, 0.1, 0.3).
- **The leakage demo is specific to the AR forecaster**, where "fit on the whole series vs. fit on a
  prefix" is a clean, precisely comparable operation. Demonstrating the same mistake for Holt-Winters
  would need a different (more approximate) construction, so it isn't included.
- **Classical decomposition assumes a fixed, known seasonal period.** It won't discover a period that
  isn't supplied, and it doesn't handle multiple overlapping seasonalities (e.g. daily + weekly) at once.
- **Synthetic data only**, with a known ground truth by design — none of this has been run against a
  real production time series.
