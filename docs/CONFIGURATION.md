# Configuration Guide

## Operating modes

- **Synthetic Demo:** functional tests against generated market data.
- **Binance Paper:** market-data-driven simulation with a virtual account.
- **Historical Laboratory:** chronological replay of historical market data under a virtual clock, with prospective simulated outcomes.

These are research and simulation modes; they do not place real Binance orders.

## Supported timeframes

`5m`, `15m`, `30m`, `1h`, `4h`, `8h`, `1d`, and `1w`.

The current application may show interval labels and other dashboard controls in Spanish. The README and technical documentation are maintained in English.

TRAIN, OOS, and robustness lengths are expressed in **candles**, not fixed calendar durations. A configuration with 2,000 candles spans very different periods at 5m versus 1h or 1d. Confirm that sufficient continuous history is available before starting a run.

## Laboratory parameters

| Setting | Meaning |
| --- | --- |
| Historical candles | Total number of candles requested for the experiment. |
| Starting offset | Historical context available before research begins. |
| TRAIN / OOS | Training and out-of-sample evaluation window lengths. |
| Robustness segments / candles per segment | Additional historical checks on frozen candidate strategies. |
| Candles per cycle | Virtual-time advancement per real processing cycle. |
| Seconds per cycle | Minimum interval between cycles; 0 disables the artificial wait. |
| Research every N candles | Virtual-time interval between research rounds. |
| Manager every N candles | Interval between portfolio-review and rotation decisions. |
| Future horizon | Number of future candles required before evaluating a prediction. |
| AI exploration | Fraction of evaluator decisions reserved for exploration. |
| Final holdout | Final chronological fraction reserved for less-adaptive evaluation. |
| PPO and symbolic fractions | Values between 0 and 1; the remainder is allocated to parametric candidates. |

## Environment variables

Refer to `.env.example` for available variables. Copy it to `.env` to override local settings. **Never commit `.env`.**

## Starting and resuming a run

Save the laboratory configuration before launching an experiment. Do not alter scientific parameters while a run is active. Stop the engine before backing up or restoring `data/`. Laboratory state and history are specific to their operating mode and interval.

## Research cautions

Avoid comparing candidate counts or returns across different timeframes without aligning calendar periods, costs, transaction constraints, risk budgets, and selection procedures. Keep the final holdout separate from repeated parameter tuning.
