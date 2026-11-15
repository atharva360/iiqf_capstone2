# Leakage rules (read before touching the model code)

1. Never `train_test_split` with shuffle. Use `models/splits.py`.
2. Fit scalers, imputers, selectors inside a `Pipeline` on **train only**.
3. Features at row t may use data up to Close(t). Nothing later. `fwd_ret` and `target` are never features.
4. Rolling-window NaNs are dropped. No `bfill`. No `fillna` from the future.
5. Embargo days between train / val / test (config `split.embargo_days`).
6. Choose model, hyperparameters and feature set on **validation**. Freeze. Test once.
7. Sequences for LSTM are built **inside** one split. Never across.
8. Portfolio estimates at rebalance date use trailing window ending the day before.
9. Do not allocate earlier periods using full-sample statistics.
10. Surprisingly good result (daily AUC > 0.6, Sharpe > 2)? Assume a bug first.

**Known limits of this scaffold (be honest in your report):**
- Several tickers share market-wide moves, so pooled rows on the same date are correlated. Test AUC has wider uncertainty than row count suggests.
- Survivorship bias: today's NIFTY 50 members are not the 2020 members.
- Index benchmark ^NSEI is a price index (no dividends) while Adj Close includes dividends. Note this.
- Single walk-forward path. Consider repeating with different test blocks.
