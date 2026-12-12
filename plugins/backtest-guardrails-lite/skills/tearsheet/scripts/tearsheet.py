#!/usr/bin/env python3
"""Honest performance tearsheet from a return series.

Usage:
  python tearsheet.py returns.csv [--col ret] [--date-col date] [--periods-per-year auto|252|365|52|12|...]
                      [--log-returns] [--benchmark-col spy] [--md out.md]

Input: CSV with a date column and a column of SIMPLE per-period returns
(0.01 = +1%). Pass --log-returns if they are log returns.

Annualization is inferred from the median spacing of dates unless given.
Common errors this script avoids: annualizing with the wrong period count,
compounding log returns as simple, max drawdown from arithmetic sums,
Sharpe on returns with NaN gaps, and reporting CAGR over the wrong span.
"""
from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import pandas as pd


def infer_periods_per_year(idx: pd.DatetimeIndex) -> float:
    if len(idx) < 3:
        return 252.0
    d = pd.Series(idx).diff().dropna().dt.total_seconds().median() / 86400
    if d <= 0:
        return 252.0
    if d < 0.9:  # intraday
        per_day = round(1 / d)
        # equities trade ~6.5h; crypto 24h. Use calendar 365 if weekend bars present.
        has_weekend = (pd.Series(idx).dt.dayofweek >= 5).any()
        return per_day * (365 if has_weekend else 252) if per_day else 252.0
    if d < 1.5:
        has_weekend = (pd.Series(idx).dt.dayofweek >= 5).any()
        return 365.0 if has_weekend else 252.0
    if d < 8:
        return 52.0
    if d < 35:
        return 12.0
    if d < 100:
        return 4.0
    return 1.0


def metrics(r: pd.Series, ppy: float, bench: pd.Series | None = None) -> dict:
    r = r.dropna()
    n = len(r)
    eq = (1 + r).cumprod()
    years = n / ppy
    total = float(eq.iloc[-1] - 1)
    cagr = float(eq.iloc[-1] ** (1 / years) - 1) if years > 0 and eq.iloc[-1] > 0 else float("nan")
    vol = float(r.std(ddof=1) * math.sqrt(ppy))
    sharpe = float(r.mean() / r.std(ddof=1) * math.sqrt(ppy)) if r.std(ddof=1) > 0 else float("nan")
    downside = r[r < 0]
    dd_dev = math.sqrt((np.minimum(r, 0) ** 2).mean()) * math.sqrt(ppy)
    sortino = float(r.mean() * ppy / dd_dev) if dd_dev > 0 else float("nan")
    peak = eq.cummax()
    dd = eq / peak - 1
    mdd = float(dd.min())
    # longest drawdown duration in periods
    underwater = (dd < 0).astype(int)
    longest, cur = 0, 0
    for u in underwater:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    calmar = cagr / abs(mdd) if mdd < 0 and not math.isnan(cagr) else float("nan")
    out = {
        "observations": n, "years": years, "periods_per_year": ppy,
        "total_return": total, "cagr": cagr, "ann_vol": vol, "sharpe": sharpe,
        "sortino": sortino, "max_drawdown": mdd, "longest_dd_periods": longest,
        "calmar": calmar, "hit_rate": float((r > 0).sum() / max(1, (r != 0).sum())),
        "best_period": float(r.max()), "worst_period": float(r.min()),
        "skew": float(r.skew()), "excess_kurtosis": float(r.kurt()),
        "pct_zero_periods": float((r == 0).mean()),
        "n_losing_periods": int(len(downside)),
    }
    if bench is not None:
        b = bench.reindex(r.index).dropna()
        rr = r.reindex(b.index)
        if len(b) > 2 and b.var() > 0:
            beta = float(np.cov(rr, b, ddof=1)[0, 1] / b.var(ddof=1))
            alpha = float((rr.mean() - beta * b.mean()) * ppy)
            out.update({"beta": beta, "alpha_ann": alpha, "corr": float(rr.corr(b))})
    # yearly table
    if isinstance(r.index, pd.DatetimeIndex):
        out["by_year"] = (1 + r).groupby(r.index.year).prod().sub(1).to_dict()
    return out


def warnings_for(m: dict) -> list[str]:
    w = []
    if m["observations"] < 252 and m["periods_per_year"] >= 252:
        w.append("Less than one year of daily data: Sharpe estimate is very noisy.")
    if m["sharpe"] > 3:
        w.append(f"Sharpe {m['sharpe']:.1f} > 3 for a non-HFT strategy is a red flag: check look-ahead, costs and fills.")
    if m["pct_zero_periods"] > 0.5:
        w.append("Over half the periods are flat: annualized Sharpe is inflated by low time-in-market only if you ignore cash rate; report exposure.")
    if m["excess_kurtosis"] > 10:
        w.append("Fat tails (excess kurtosis > 10): Sharpe hides crash risk. Look at worst period and drawdown.")
    if m["skew"] < -1:
        w.append("Strong negative skew: typical of short-vol / martingale profiles.")
    if not math.isnan(m["calmar"]) and m["calmar"] > 5:
        w.append("Calmar > 5 is rare in real trading: verify execution assumptions.")
    return w


def to_markdown(m: dict) -> str:
    pct = lambda x: f"{x*100:.2f}%"  # noqa: E731
    rows = [
        ("Observations", f"{m['observations']} ({m['years']:.1f} yrs, {m['periods_per_year']:.0f}/yr)"),
        ("Total return", pct(m["total_return"])), ("CAGR", pct(m["cagr"])),
        ("Ann. volatility", pct(m["ann_vol"])), ("Sharpe", f"{m['sharpe']:.2f}"),
        ("Sortino", f"{m['sortino']:.2f}"), ("Max drawdown", pct(m["max_drawdown"])),
        ("Longest drawdown", f"{m['longest_dd_periods']} periods"), ("Calmar", f"{m['calmar']:.2f}"),
        ("Hit rate", pct(m["hit_rate"])), ("Best / worst period", f"{pct(m['best_period'])} / {pct(m['worst_period'])}"),
        ("Skew / excess kurtosis", f"{m['skew']:.2f} / {m['excess_kurtosis']:.2f}"),
    ]
    if "beta" in m:
        rows += [("Beta", f"{m['beta']:.2f}"), ("Alpha (ann.)", pct(m["alpha_ann"])), ("Correlation", f"{m['corr']:.2f}")]
    s = "| Metric | Value |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows)
    if m.get("by_year"):
        s += "\n\n| Year | Return |\n|---|---|\n" + "\n".join(f"| {y} | {pct(v)} |" for y, v in m["by_year"].items())
    w = warnings_for(m)
    if w:
        s += "\n\n**Warnings**\n" + "\n".join(f"- {x}" for x in w)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--col")
    ap.add_argument("--date-col")
    ap.add_argument("--periods-per-year", default="auto")
    ap.add_argument("--log-returns", action="store_true")
    ap.add_argument("--benchmark-col")
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.csv)
    dcol = a.date_col or next((c for c in df.columns if c.lower() in ("date", "datetime", "time", "timestamp")), None)
    if dcol:
        df[dcol] = pd.to_datetime(df[dcol])
        df = df.set_index(dcol).sort_index()
    col = a.col or df.select_dtypes("number").columns[0]
    r = df[col].astype(float)
    if a.log_returns:
        r = np.expm1(r)
    ppy = infer_periods_per_year(df.index) if (a.periods_per_year == "auto" and isinstance(df.index, pd.DatetimeIndex)) \
        else (252.0 if a.periods_per_year == "auto" else float(a.periods_per_year))
    bench = df[a.benchmark_col].astype(float) if a.benchmark_col else None
    m = metrics(r, ppy, bench)
    md = to_markdown(m)
    print(md)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md + "\n")


if __name__ == "__main__":
    sys.exit(main())
