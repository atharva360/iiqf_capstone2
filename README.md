# IIQF Capstone: Market Direction, Forecasting, Portfolios and Recommendations

Repeatable research pipeline for the five questions in the brief: next-session direction, important
indicators, forecasts of return/risk, portfolio allocation, and investor-profile stock ranking.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make test          # 14 tests; must be green
make demo          # offline run on SYNTHETIC data (proves wiring, not finance)
make run           # real Yahoo Finance data (needs internet)
```
No `make`? Use `PYTHONPATH=src python scripts/run_pipeline.py --offline` (Windows: `set PYTHONPATH=src`).

Before the first real run: open `config/config.yaml`, **verify the tickers**, check dates, and set the risk-free rate.

## Where things are

```
config/config.yaml      every assumption in one place
src/capstone/           data, features, models, explain, forecast, portfolio, recommend, agents, pipeline.py
scripts/run_pipeline.py run all phases (or --until D)
tests/                  leakage, portfolio, end-to-end
notebooks/              plots and narrative (logic stays in src)
data/{raw,interim,processed}   generated, git-ignored
reports/{tables,figures}       generated outputs; report/ holds your written submission
logs/                           generated runner, test, and per-agent/phase logs (git-ignored)
docs/                   ARCHITECTURE, PHASE_CHECKLIST, LEAKAGE_RULES
```

Logs stay concise: each agent/phase writes to its own `phase_<letter>_<agent>.log`, while
`pipeline_runner.log`, `main.log`, and `test_runner.log` are separate. Errors include the
originating file and method where available.

## Workflow per phase
1. Read the phase in `docs/PHASE_CHECKLIST.md`.
2. Run `make phase-X` (A..H). Inspect `reports/tables/`.
3. Plot and explain in the matching notebook.
4. `make test`. Commit.
5. Write the section in `report/` (add your own report file).

## Honest-results rule
Daily direction is close to a coin flip. A model near 50-54% AUC with costs eaten is a valid, defensible
finding. Report it plainly. Suspiciously strong numbers get flagged by the supervisor: investigate leakage first.

## Disclaimer
Research prototype. Not investment advice. Forecasts are uncertain; back-tests do not guarantee future returns.
