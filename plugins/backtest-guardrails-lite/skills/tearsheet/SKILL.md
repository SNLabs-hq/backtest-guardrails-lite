---
name: tearsheet
description: Compute a correct performance tearsheet (CAGR, Sharpe, Sortino, max drawdown, Calmar, yearly returns, beta/alpha) from a return series with automatic annualization and red-flag warnings. Use when the user asks for backtest metrics, performance stats or a strategy summary.
---

# Tearsheet

1. Get a CSV of per-period SIMPLE returns with a date column. If the user has an equity curve, convert with `pct_change()`; if log returns, pass `--log-returns`.
2. Run: `python "${CLAUDE_SKILL_DIR}/scripts/tearsheet.py" <csv> --col <ret> [--benchmark-col <bench>] [--md tearsheet.md]`
   Annualization is inferred from date spacing (252 trading days, 365 for crypto/weekend data, intraday scaled). Override with `--periods-per-year` if wrong.
3. Present the markdown table and the warnings. Do not drop warnings.
4. Common mistakes to flag if you see them in the user's own metric code: annualizing with sqrt(365) on trading-day data; summing returns instead of compounding; Sharpe computed on an equity curve instead of returns; drawdown computed on cumulative sum; mixing log and simple returns.
