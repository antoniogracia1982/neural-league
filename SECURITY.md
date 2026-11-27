# Security Policy

## Responsible disclosure

Neural League is designed for local quantitative research and simulated trading. Do not publish exchange credentials, API tokens, user directories, account snapshots, paper-trading databases, research history, or personal information in issues, commits, or screenshots.

Local `data/`, `logs/`, `.env`, SQLite files, and Python virtual environments are excluded by `.gitignore`. This is a precaution, not a substitute for checking every file before committing.

When reporting a defect, share a minimal anonymized reproduction rather than a complete database or private dataset.

## Reporting vulnerabilities

Use the repository's **Security → Report a vulnerability** feature if enabled. Otherwise, contact the repository maintainer privately before disclosing details that could be exploited.

## Supported scope

This software is intended for paper simulation and historical experimentation. It is **not** a validated live-order execution product. Do not supply exchange credentials with trading privileges.

The dashboard is intended to run locally. Do not expose it to the public internet without an appropriate authentication, authorization, network, and security design.

## Risk statement

Statistical overfitting, future-information leakage, model-selection bias, simulated execution assumptions, and dependency vulnerabilities can undermine research results. Code review and passing tests do not eliminate those risks.
