# Contributing

Thank you for your interest in improving Neural League.

## Reporting bugs

Open an issue with the application version, operating system, reproducible steps, expected behavior, and actual behavior. Include a minimal, sanitized log or sample where useful. Never include credentials, personally identifying information, live account details, or local databases.

## Proposing changes

Keep functional changes, performance improvements, and research-methodology changes separate whenever practical. For mathematical, simulation, or data-processing changes, include deterministic tests that compare behavior before and after the change.

## Local tests

~~~bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q tests
~~~

Contributions must preserve the laboratory's chronological information boundaries. No training, selection, or portfolio action may access market outcomes that occur after the active virtual timestamp.

## Research integrity

Explain changes to transaction-cost assumptions, backtest windows, candidate-selection rules, model evaluation, and risk constraints. Do not describe simulated returns as verified live trading performance.

## License and intellectual property

The repository currently has **no open-source license**. Please contact the maintainer before contributing code or assuming rights to reuse, modify, or redistribute the project. An explicit contribution and licensing policy should be established before accepting external code contributions.
