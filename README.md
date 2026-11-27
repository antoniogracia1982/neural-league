# Neural League

**Neural League 1.0.0** is a locally hosted quantitative research platform for BTC/USDC. It combines experimental strategy generation, machine-learning-based evaluation, chronological historical replay, paper trading, correlation analysis, and portfolio management simulations.

> **Research software — not a trading signal service.** Results, forecasts, backtests, and simulated returns are not investment advice or evidence of future profitability. The project does **not** place live orders on Binance.

## Overview

| Area | Capabilities |
| --- | --- |
| Strategy research | Three candidate families: PPO neural policies, evolved parametric indicators, and symbolic mathematical expressions generated through genetic programming. |
| Historical laboratory | Chronological replay of Binance candles under a virtual clock, with restrictions on future-data access. |
| Evaluation | Training (TRAIN), out-of-sample checks (OOS), multi-segment robustness tests, prospective outcome predictions, and delayed counterfactual labels. |
| Portfolio simulation | TOP/SHADOW candidate pools, portfolio correlation analysis, rotation rules, and simulated risk limits. |
| Diagnostics | Equity and drawdown charts, selection and ranking diagnostics, family-level comparisons, and research performance monitoring. |
| Operating modes | Synthetic Demo, Binance Paper, and Historical Laboratory; local SQLite persistence. |

Neural League is an experimental platform. Its filtering, model selection, and portfolio policies require independent validation before any real-world deployment.

## Requirements

- Python **3.11 or later**
- Windows, Linux, or macOS
- Internet access to install dependencies and retrieve public market data
- No exchange trading credentials required for the public-data research and paper-trading workflows

## Getting started

**Windows:** extract or clone the repository, then run `iniciar_windows.bat`. If port 8501 is already occupied, use `iniciar_windows_8502.bat` instead.

**Linux / macOS:**

~~~bash
chmod +x iniciar_linux_mac.sh
./iniciar_linux_mac.sh
~~~

Open **http://127.0.0.1:8501** (or **http://127.0.0.1:8502** for the alternate Windows launcher).

The launch scripts set up a local Python environment and install required dependencies when necessary.

**Manual setup:**

~~~bash
python -m venv .venv
# Activate .venv using the command appropriate for your operating system.
python -m pip install -r requirements.txt
python app.py
~~~

For custom local settings, copy `.env.example` to `.env` and adjust it as needed. Configure the laboratory's research parameters from its dashboard **before** beginning an experiment.

## Running a research experiment

1. Select **Binance Laboratory** in the application (the current interface may display the Spanish label *Binance Laboratorio*).
2. Choose the candle interval and the amount of historical data available for the instrument.
3. Configure TRAIN, OOS, robustness windows, future evaluation horizon, final holdout, and strategy-family proportions.
4. Save the configuration and start chronological replay.
5. Review prospective outcomes, model-selection quality, portfolio correlations, and aggregate risk.
6. Evaluate the final holdout **without repeatedly tuning to its results**, then compare findings against later prospective paper-trading observations.

Historical coverage depends on when the instrument started trading and on the requested interval. Missing candles must not be fabricated to satisfy a requested sample size.

## System architecture

~~~text
                   Historical data / Synthetic Demo / Binance Paper
                                        |
                                  Research engine
                     +------------------+------------------+
                     |                  |                  |
                  PPO policies    Parametric signals   Symbolic expressions
                     +------------------+------------------+
                                        |
                              TRAIN / OOS / robustness
                                        |
                               Outcome evaluation
                                        |
                             TOP / SHADOW / manager
                                        |
                         Paper replay / counterfactuals
                                        |
                           Storage and diagnostics
~~~

Core modules include `laboratory.py`, `neural.py`, `indicators.py`, `symbolic.py`, `evaluator.py`, `manager.py`, and `storage_v5.py`. See [Architecture](docs/ARCHITECTURE.md).

## Documentation

- [System architecture](docs/ARCHITECTURE.md)
- [Research methodology and validation limitations](docs/METHODOLOGY.md)
- [Configuration and timeframes](docs/CONFIGURATION.md)
- [Security and responsible reporting](SECURITY.md)
- [Contributing and testing](CONTRIBUTING.md)

## Tests

~~~bash
python -m pip install pytest
python -m pytest -q tests
~~~

The local test suite run while preparing the 1.0.0 release reported **166 passing tests**. Coverage of selected code paths does not establish profitability, performance under all market conditions, or freedom from defects. The repository also includes a GitHub Actions workflow for Python 3.11 and 3.12.

## Data protection and operational safety

Historical downloads, laboratory state, logs, SQLite databases, and local `.env` files should remain on your machine. **Do not commit credentials, account snapshots, local databases, or research logs.** The `.gitignore` file excludes common local data and environment paths, but always review staged files before publishing.

The dashboard is intended for local use. Do not expose it directly to the public internet without authentication, access controls, and an appropriate security review.

## Project status and licensing

**Version:** 1.0.0 · **Status:** research and paper simulation

OHLCV replay cannot fully reproduce order-book liquidity, slippage, rejection, and live execution behavior. A durable, profitable out-of-sample advantage has **not** been demonstrated.

**License:** No open-source license has been granted at this stage. Source visibility does not, by itself, authorize reuse, modification, or redistribution.
