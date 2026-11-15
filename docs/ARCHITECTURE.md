# Architecture

## Design principles
1. **One config, one pipeline.** Every assumption (tickers, dates, costs, limits) lives in `config/config.yaml`.
2. **Phases are pure functions over shared state.** `pipeline.phase_a ... phase_h` read/write a state dict and save tables to `reports/tables/`. Agents wrap them; notebooks can call them too.
3. **Leakage is a test failure, not a code review comment.** `tests/test_leakage.py` proves indicators are causal, targets are next-day, splits are chronological.
4. **Test set is touched once.** Select models and features on validation. Freeze (`frozen_features.json`). Then evaluate on test.
5. **Optional heavy deps degrade gracefully.** No torch -> sklearn MLP. No statsmodels/arch -> baselines + EWMA. No shap -> permutation importance. Supervisor warns loudly.

## System diagram

```
                    config/config.yaml
                            |
   Yahoo Finance --> [A Data] --> data/interim/panel.csv + data_quality.json
                            |
                    [B Indicators + target] --> data/processed/dataset.csv
                            |
          chronological split (train | val | test, embargo gap)
                            |
   [C Classifiers] --val--> best model --> [D Importance] --> frozen_features.json
                                                  |
                          [E Neural net on frozen features]  -- compare on TEST
                            |
   [F Forecast: return + vol, rolling origin]  --> fc_ret, fc_vol
                            |
   [G Portfolio back-test: EW | MinVar | MaxSharpe, OOS only, costs]
                            |
   [H Recommendation engine: filters -> weighted score -> weights]
                            |
   [I Supervisor] validates all, flags leakage smells --> reports/supervisor_report.md
                            |
                     HUMAN REVIEW (required)
```

## Data contract (panel, one row per ticker per day)
`Date(index) Open High Low Close "Adj Close" Volume Ticker ret log_ret`. O/H/L/C are rescaled by Adj/Close so all prices share one adjustment. Modelling price = **Adj Close** (stated in config and data_quality.json).

## Timing contract
Row `t` features use data up to Close(t). `target(t)=1` if `Close(t+1) > Close(t)`. `fwd_ret(t)` exists only for the economic check and is excluded from features by name and by assertion. Set `features.extra_feature_lag: 1` for a stricter pre-open decision.

## Module map

| Phase | Module | Key outputs |
|---|---|---|
| A | `data/acquire.py`, `clean.py` | panel, per-stock frames, data-quality report |
| B | `features/indicators.py`, `target.py` | 30 indicators, dataset, latest row per ticker |
| C | `models/classifiers.py`, `splits.py` | validation metrics, walk-forward table, economics |
| D | `explain/importance.py` | ranked indicator table, correlated pairs, frozen list |
| E | `models/neural.py` | MLP (torch) / LSTM sequences / sklearn fallback |
| F | `forecast/timeseries.py` | rolling-origin return and vol forecast errors |
| G | `portfolio/optimizers.py`, `backtest.py` | performance, weights per rebalance |
| H | `recommend/engine.py` | ranked watchlist per profile |
| I | `agents/workflow.py` | 8 agents + supervisor report |

## Decisions you must defend in the report
- **Pooled vs per-stock model.** Default is pooled, ticker-agnostic (more data, scale-free features). Say why.
- **Close vs Adj Close.** Adj Close for returns; OHLC rescaled to match.
- **Metric choice.** Daily direction is ~50/50; accuracy alone misleads. Report F1, balanced accuracy, AUC, and the cost-adjusted strategy.
- **Honest result.** Daily direction AUC far above 0.55 should make you suspect leakage, not celebrate. The supervisor flags AUC > 0.65 and Sharpe > 2.5.
- **Assumptions to verify:** risk-free rate, cost/slippage bps, ticker validity.

## Agent design (Phase I)
Deterministic wrappers now (reproducible, gradable). Each returns `AgentResult(status, summary, warnings, timestamp)`. Agents refuse to run if upstream outputs are missing. Supervisor stops the chain on failure, checks timestamps, writes a report marked **PENDING HUMAN REVIEW**. To add an LLM later, replace only an agent's `run()`.

## Extending
- New indicator: add to `compute_indicators`, add prefix to `FEATURE_INFO`, run `make test`.
- New model: add to `get_models`. Everything downstream picks it up.
- New portfolio rule: add to `STRATEGIES` with signature `(mu, cov, max_w)`.
