---
name: lookahead-audit
description: Find look-ahead bias and data leakage in trading backtest code (pandas, numpy, scikit-learn, notebooks). Use when the user asks to check, review or debug a backtest, a trading strategy, an alpha signal, or a suspiciously good Sharpe ratio.
---

# Look-ahead audit

Goal: prove that every number used to decide a trade at time t was knowable at time t.

## Steps

1. Run the static scanner on the strategy code (files or folders, `.py` and `.ipynb`):
   `python "${CLAUDE_SKILL_DIR}/scripts/scan_lookahead.py" <paths> --min-severity low`
   Exit code 1 means at least one HIGH finding.
2. For every finding, open the code and classify it: **leak**, **ok (label only)**, or **ok (explain why)**. The scanner is heuristic; never report a finding as a bug without reading the code around it.
3. Then do the manual timing trace the scanner cannot do (see `reference.md`, section "Timing trace"):
   - For the signal, write down: data timestamp -> decision time -> execution price -> return period it earns.
   - The execution price must come strictly after the decision time (next open, or a close you could still trade with a stated MOC assumption).
4. Check the data-side leaks in `reference.md` (restated fundamentals, point-in-time universe, timezone joins, adjusted prices for price-level rules).
5. Report in this format:

```
## Look-ahead audit: <file>
Verdict: CLEAN | LEAKS FOUND | NEEDS INFO
| # | Line | Issue | Impact | Fix |
Timing trace: <signal data time> -> <decision> -> <fill> -> <return earned>
Re-run needed: yes/no (what to change first)
```

6. If leaks were found, offer to patch them. After patching, re-run the scanner and re-run the backtest; expect the Sharpe to drop. A drop is the fix working, not a regression.

## Rules

- Suppress a confirmed false positive with an inline `# noqa: lookahead` comment and a reason, never by deleting the check.
- `shift(-n)` is legitimate only for targets/labels. Make sure labels never flow into features (search for the label column name in feature code).
- Treat a Sharpe above 3 on daily bars, or a near-straight equity curve, as a leak until proven otherwise.
