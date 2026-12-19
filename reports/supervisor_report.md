# Supervisor report

**STATUS: PENDING HUMAN REVIEW. Nothing here is approved.**

> RESEARCH PROTOTYPE - NOT PERSONALISED FINANCIAL ADVICE. Forecasts are uncertain and can be wrong. Back-tests do not guarantee future results. Assess suitability yourself.

## Agent log
- `data_acquisition` (phase A): **ok** at 2026-12-19T16:03:27.190822+00:00
- `indicator_engineering` (phase B): **ok** at 2026-12-19T16:03:28.033129+00:00
- `market_prediction` (phase C+E): **ok** at 2026-12-19T16:03:39.489157+00:00
- `explainability` (phase D): **warning** at 2026-12-19T16:03:46.139793+00:00
  - warning: shap not installed: permutation importance only
- `market_prediction` (phase C+E): **warning** at 2026-12-19T16:03:49.483794+00:00
  - warning: torch missing: sklearn MLP fallback used (no early stopping)
- `forecasting` (phase F): **warning** at 2026-12-19T16:03:50.290787+00:00
  - warning: arch missing: GARCH skipped
  - warning: statsmodels missing: ARIMA skipped
- `portfolio` (phase G): **ok** at 2026-12-19T16:03:50.757641+00:00
- `recommendation` (phase H): **ok** at 2026-12-19T16:03:50.839048+00:00

## Supervisor flags
- none

## Out-of-sample portfolio performance

|                 |   cum_return |   ann_return |   ann_vol |   sharpe |   max_drawdown |   sortino |   total_turnover |   total_cost_drag |
|:----------------|-------------:|-------------:|----------:|---------:|---------------:|----------:|-----------------:|------------------:|
| equal_weight    |      -0.0049 |      -0.0047 |    0.1536 |  -0.4214 |        -0.1723 |   -0.673  |           0.5539 |            0.0008 |
| min_variance    |      -0.0694 |      -0.0666 |    0.1526 |  -0.8299 |        -0.2135 |   -1.2881 |           2.8455 |            0.0043 |
| max_sharpe      |      -0.024  |      -0.023  |    0.1753 |  -0.4736 |        -0.1875 |   -0.6852 |           7.0331 |            0.0105 |
| benchmark_index |      -0.006  |      -0.0058 |    0.1455 |  -0.4524 |        -0.1556 |   -0.6954 |         nan      |          nan      |