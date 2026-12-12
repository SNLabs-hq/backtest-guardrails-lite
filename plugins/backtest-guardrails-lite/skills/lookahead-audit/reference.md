# Look-ahead and leakage catalog

## Timing trace (do this by hand for every strategy)

| Step | Question | Common bug |
|---|---|---|
| Data stamp | What time does the row's timestamp mean: bar open, bar close, or publication? | Daily bar stamped at 00:00 but containing the 16:00 close |
| Availability | When was the value actually available? | Fundamentals stamped with period end, released 30-90 days later |
| Decision | When does the code decide? | Decision uses close of the same bar it trades |
| Fill | At what price? | Filling at the close that generated the signal, or at the bar's high/low |
| Return earned | Which return does the position earn? | `signal * ret` with no shift earns the bar that created the signal |

Correct vectorized pattern for daily close-to-close signals: `pnl = signal.shift(1) * ret`.
Correct pattern for next-open execution: `pnl = signal.shift(1) * (close / open - 1)` for the entry day, then close-to-close.

## Code-side leaks (scanner rule ids)

- LA001 negative shift. Labels only.
- LA002 bfill / backfill. Copies future into past.
- LA003 centered rolling windows.
- LA004 interpolate. Uses the next known point.
- LA005 two-sided filters and peak finders (filtfilt, savgol, find_peaks, argrelextrema, zigzag). Peaks are only known after N bars.
- LA006 full-sample z-score / normalization.
- LA007 fit / fit_transform on data that includes the test period. Includes PCA, scalers, imputers, target encoders, feature selectors.
- LA008 train_test_split with shuffle.
- LA009 / LA010 plain or shuffled k-fold on time series. Use purged k-fold with an embargo, or walk-forward splits.
- LA011 qcut / pct rank over the whole history instead of per date.
- LA012 same-bar signal times return.
- LA013 whole-series max/min/mean as thresholds.
- LA014 resample label/closed defaults on intraday data.
- LA015 merge_asof forward/nearest joins.
- LA016 adjusted prices used for price-level rules.
- LA017 current index constituents (survivorship).
- LA018 iloc[-1] inside a loop over full data.
- LA019 dropna over a panel that removes names that die later.

## Data-side leaks (scanner cannot see these)

- **Restated data**: fundamentals and macro series are revised. Use point-in-time (as-reported) vintages.
- **Publication lag**: earnings, 13F (45 days), COT (Friday for Tuesday data), CPI. Join on release time.
- **Survivorship**: universe built from today's index members or today's listed coins. Use point-in-time constituents, including delisted names.
- **Corporate actions**: splits applied to prices but not to volume or share counts, or vice versa.
- **Timezones**: joining a UTC crypto feed to an exchange-local equity feed shifts one by hours.
- **Vendor back-fill**: vendors add history for newly covered symbols; a symbol "existing" in 2015 data may have been added in 2022.
- **Hyperparameter leakage**: choosing parameters after looking at the full-period result, then reporting that same period. Count every variant you try and deflate the Sharpe for the number of trials.
