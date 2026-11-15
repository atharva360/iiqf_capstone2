# Phase checklist: what the brief asks vs where it lives

Tick when done AND written up in the report.

## A. Data (`phase_a`)
- [ ] 5-10 liquid stocks, one exchange; tickers verified (`config.yaml`)
- [ ] Same six-year window; missing dates/suspensions/listing dates recorded (`data_quality.json`)
- [ ] Per-stock frames + combined panel with Ticker
- [ ] Duplicates, missing, non-trading days, zero/negative prices, volume outliers checked
- [ ] Chronological, no shuffling
- [ ] Simple + log returns; distributions inspected  **-> notebook 01 (plots)**
- [ ] Plots: price, returns, rolling vol, volume per stock  **-> notebook 01**
- [ ] State Close vs Adj Close  (done in config; repeat in report)

## B. Indicators (`phase_b`)
- [ ] All listed families present (30 implemented) + explain formula, look-back, intuition  (`FEATURE_INFO`; expand in report)
- [ ] Target defined: UP=1 if Close(t+1) > Close(t)
- [ ] Rolling-window NaN rows dropped, never back-filled
- [ ] No future info (`test_leakage.py` green)

## C. Classification (`phase_c`)
- [ ] Majority baseline + logistic regression
- [ ] Decision tree, random forest
- [ ] Boosting (HistGB built in; XGBoost/LightGBM auto-added if installed)
- [ ] Chronological split + walk-forward (no random split)
- [ ] Scaling/imputation inside Pipeline (train only)
- [ ] Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, class balance
- [ ] Compare to baseline; economic meaning after transaction costs (`strategy_economics`)

## D. Importance (`phase_d`)
- [ ] Permutation importance (+ SHAP if installed)  [add SHAP plots in notebook 03]
- [ ] RFE / L1 logistic for compact set (`rfe_selection`, `l1_selection` available; compare in notebook)
- [ ] Ranked table: name, score, direction, business explanation
- [ ] Correlated indicators checked; no causal claims
- [ ] Compact set chosen on validation, frozen before test

## E. Neural network (`phase_e`)
- [ ] MLP on selected indicators, ReLU, dropout/L2, sigmoid, BCE, Adam, early stopping
- [ ] LSTM/GRU sequences 20-60 days, windows never cross splits (`train_torch_lstm`)
- [ ] Compare with best conventional model on same untouched test
- [ ] Report architecture, epochs, batch, lr, regularisation, early-stop rule, metrics; discuss overfitting

## F. Forecasting (`phase_f`)
- [ ] ARIMA on returns with ACF/PACF + stationarity diagnostics  [plots in notebook 04]
- [ ] SARIMAX with indicators known at forecast origin  [extend `timeseries.py`]
- [ ] GARCH(1,1) + asymmetric (GJR) vol
- [ ] Rolling-origin only; MAE/RMSE vs zero and historical-mean baselines
- [ ] Vol vs realised proxy; QLIKE/RMSE
- [ ] Actual vs forecast plots with intervals; explain horizon and use in portfolio stage

## G. Portfolio (`phase_g`)
- [ ] Equal-weight, min-variance, max-Sharpe (long-only, max weight)
- [ ] State capital, rebalance frequency, long-only, max weight, cash treatment (config)
- [ ] mu/cov from past data only (`test_backtest_uses_only_past`)
- [ ] Costs + slippage + turnover; state taxes/impact excluded
- [ ] Separate OOS period; benchmark index; drawdowns
- [ ] Cum/annual return, vol, Sharpe (state rf), max DD, Sortino, turnover, weights per rebalance

## H. Recommendation (`phase_h`)
- [ ] Inputs: profile, horizon, max drawdown, universe  [horizon: add to engine if needed]
- [ ] Features: P(up), forecast return/vol, momentum, liquidity, confidence
- [ ] Risk filters; documented weighted score; reasons per stock
- [ ] Output: watchlist, weights, risk summary, key indicators, model date, inclusion/exclusion reasons
- [ ] Disclaimer present

## I. Agents (optional) (`agents/workflow.py`)
- [ ] 8 agents + supervisor; human review gate
