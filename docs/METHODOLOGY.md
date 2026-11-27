# Research Methodology

## Objective

Neural League investigates whether different families of candidate strategies can produce positive **prospective net outcomes**, and whether a learned evaluator can select better candidates than simple baselines while accounting for portfolio risk and correlation.

## Candidate families

1. **PPO neural policies:** strategies trained through interaction with a market simulation environment.
2. **Parametric indicators:** configurable combinations and thresholds of indicators, improved through an evolutionary process.
3. **Symbolic expressions:** mathematical formulas generated from a limited set of input variables and operators, subject to expression-size and depth constraints.

Symbolic formulas are **not unrestricted executable programs**. Their permitted operators are predefined. All candidate families are subject to subsequent evaluation.

## Chronological research design

- **TRAIN:** data used to generate or fit a candidate strategy.
- **OOS and robustness:** historical diagnostic windows on frozen weights or expressions; they do not automatically provide complete statistical independence.
- **Prospective replay:** market observations that had not yet been revealed when a prediction was recorded.
- **Final holdout:** the final chronological segment intended for evaluation with adaptive processes frozen.

Repeatedly testing new methods on the same historical sample can overfit the **research process itself**. If parameters are changed after inspecting the final holdout, that interval no longer provides an untouched independent test.

## Metrics worth monitoring

- Prospective net profit and drawdown, adjusted for exposure and simulated costs.
- Ranking discrimination and calibration of predicted success probabilities against simple selection baselines.
- AI-directed selection compared with exploratory or random selection, recording the decision mode for each choice.
- Outcomes by decision date and strategy-generation family.
- Correlation of time-aligned strategy returns and coincident losses within the TOP portfolio.
- Effective quantity of distinct time periods and dependence among overlapping future labels.

## Controlled comparisons

A meaningful A/B comparison holds the instrument universe, decision periods, costs, exposure limits, starting capital, and research budget constant. Multiple random seeds and independent chronological evaluations should be included where possible.

The `comparar_laboratorios.py` utility supports simulated comparisons, but does not replace later prospective paper-trading validation.

## Limitations

OHLCV candles do not reproduce the complete order book, transaction-level liquidity, realistic slippage, exchange rejections, or all live execution conditions. Predictive or profitable-looking historical outcomes do not establish future profitability.

The share of approved candidates is **not** a measure of strategy quality. Thousands of overlapping future labels must not be counted as thousands of independent experiments.

This research platform is not an investment recommendation, live trading system, or guarantee of financial returns.
