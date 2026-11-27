# System Architecture

Neural League is a locally hosted application built with Python, FastAPI, JavaScript, and SQLite. Both the API server and dashboard run on the user's computer.

## Main components

| Module | Responsibility |
| --- | --- |
| `app.py` | API endpoints, operating modes, dashboard integration, and download interfaces. |
| `market.py` and `universe.py` | Market data access and instrument universe selection. |
| `laboratory.py` | Historical data retrieval, the virtual clock, and chronological progression. |
| `neural.py` | PPO neural policies and market observations. |
| `indicators.py` | Evolvable parametric indicator strategies. |
| `symbolic.py` | Mathematical expression trees evolved within a restricted grammar. |
| `robustness.py` | Historical segment testing and robustness diagnostics. |
| `evaluator.py` and `nonlinear_evaluator.py` | Learning from and forecasting prospective research outcomes. |
| `manager.py` and `adaptive_manager.py` | Simulated portfolio admission, monitoring, and rotation. |
| `counterfactual.py` | Subsequent outcomes of frozen candidate policies. |
| `storage_v5.py` and `archive_store.py` | Persistent state, archive data, and local SQLite indexes. |
| `research_diagnostics.py` | Selection diagnostics, predictive-ranking analysis, and candidate-family comparisons. |
| `static/` | Local web dashboard. |

## Chronological information boundaries

The historical laboratory maintains an anchor and a virtual cursor. At each simulated decision point, research and trading decisions should use only information available at or before that point. Outcome predictions are recorded before their future evaluation horizon has elapsed.

Prospective labels may overlap in time; overlapping labels must not be treated as independent trials. The final holdout is intended to reduce adaptive reuse of the same future observations. See [Research methodology](METHODOLOGY.md).

## Persistence and recovery

The application stores state in local SQLite databases for its operating modes, with an additional laboratory history archive. Stop the application before taking consistent backups or changing scientific configuration. Never run multiple engines against the same database files.

## Execution scope

The code supports simulated execution and public-market-data ingestion. It does not provide a validated Binance live-order execution product.

## Engineering notes

Preserve determinism in tests, document the virtual-time assumptions, and verify that changes to filtering, ranking, or portfolio rotation do not introduce look-ahead bias.
