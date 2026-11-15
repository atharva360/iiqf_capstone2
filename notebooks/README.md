# Notebooks

Notebooks are for **plots and narrative**. Logic stays in `src/capstone`. Import it:

```python
import sys; sys.path.insert(0, "../src")
from capstone.config import load_config
from capstone import pipeline as P
state, cfg = {}, load_config()
P.phase_a(state, cfg, offline=False)
```

Suggested notebooks (create as you go):
1. `01_data_exploration.ipynb` - Phase A plots (price, returns, rolling vol, volume)
2. `02_indicators.ipynb` - indicator formulas, intuition, correlation heatmap
3. `03_models_and_shap.ipynb` - Phase C/D metrics, confusion matrices, SHAP plots
4. `04_forecasting.ipynb` - ACF/PACF, ARIMA/GARCH, actual vs forecast with intervals
5. `05_portfolio.ipynb` - equity curves, drawdowns, weights over time
6. `06_recommendations.ipynb` - ranked watchlist per profile

Clear outputs before committing large notebooks.
