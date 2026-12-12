# Backtest Guardrails Lite: look-ahead bias scanner for Claude Code

Free Claude Code skills that catch the #1 reason backtests look too good: **look-ahead bias and data leakage**.

- `lookahead-audit`: 19-rule static scanner for `.py` and `.ipynb` (negative shifts, bfill, centered windows, full-sample z-scores, shuffled splits, same-bar signal x return, two-sided filters, merge_asof forward joins, and more), plus a timing-trace checklist Claude walks through with you.
- `tearsheet`: correct CAGR / Sharpe / Sortino / max drawdown / Calmar with automatic annualization and red-flag warnings (Sharpe > 3, fat tails, mostly-flat returns).

Needs Python 3.10+, numpy, pandas.

## Install
```
/plugin marketplace add SNLabs-hq/backtest-guardrails-lite
/plugin install backtest-guardrails-lite@backtest-guardrails-lite
```
Or copy `plugins/backtest-guardrails-lite/skills/*` into `~/.claude/skills/`.

Scanner without Claude:
```
pip install -r requirements.txt
python examples/make_data.py   # synthetic demo data
python plugins/backtest-guardrails-lite/skills/lookahead-audit/scripts/scan_lookahead.py examples/leaky_strategy.py
```
`examples/leaky_strategy.py` hides 7 classic bugs; the scanner flags 6 as HIGH.

## Full version
**[Backtest Guardrails](https://snlabs.gumroad.com/l/backtest-guardrails)** adds 6 more skills: a one-command `backtest-review` that writes a verdict report, survivorship + bad-data audit, transaction-cost sweep with break-even bps, Deflated Sharpe Ratio + Probability of Backtest Overfitting, purged k-fold / walk-forward CV for ML models, and an honest trial log. Tested implementations (the DSR reproduces the published worked example).

By SNLabs. Not financial advice. Research tooling only.
