#!/usr/bin/env python3
"""Static scanner for look-ahead bias and leakage patterns in backtest code.

Usage:
    python scan_lookahead.py PATH [PATH ...] [--json] [--min-severity low|medium|high]

Scans .py files and Jupyter notebooks (.ipynb). Prints findings with file,
line, rule id, severity and a fix hint. Exit code 1 if any HIGH finding.

It is a heuristic linter: it finds code that is *often* a leak. Every
finding must be confirmed by reading the surrounding code.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

SEV_ORDER = {"low": 0, "medium": 1, "high": 2}


@dataclass
class Rule:
    id: str
    severity: str
    pattern: re.Pattern
    message: str
    fix: str
    unless: re.Pattern | None = None  # skip line if this also matches


def r(p: str) -> re.Pattern:
    return re.compile(p)


RULES: list[Rule] = [
    Rule("LA001", "high", r(r"\.shift\(\s*-\s*\d"),
         "Negative shift pulls future values onto the current row.",
         "Only OK for building a *label/target*. Never let it reach features or signals. Keep labels in a separate frame."),
    Rule("LA002", "high", r(r"\b(bfill|backfill)\b|method\s*=\s*['\"](bfill|backfill)['\"]"),
         "Backward fill copies future values into past gaps.",
         "Use ffill (forward fill) or drop the rows."),
    Rule("LA003", "high", r(r"rolling\([^)]*center\s*=\s*True"),
         "Centered rolling window uses future bars.",
         "Use a trailing window (center=False, the default)."),
    Rule("LA004", "high", r(r"\.interpolate\("),
         "Interpolation (linear, spline...) uses the next known value, which is in the future.",
         "Use ffill, or interpolate only inside the training window and never on live features."),
    Rule("LA005", "high", r(r"\b(filtfilt|savgol_filter|hilbert|argrelextrema|find_peaks)\b"),
         "Zero-phase / two-sided filter or peak finder: each output point depends on future samples.",
         "Use causal filters (lfilter, EMA) or confirm peaks only after N bars have passed."),
    Rule("LA006", "high",
         r(r"\(\s*([\w\.\[\]'\"]+)\s*-\s*\1\.mean\(\)\s*\)\s*/\s*\1\.std\(\)"),
         "Full-sample z-score: mean and std are computed over the whole history, including the future.",
         "Use rolling or expanding mean/std, shifted by one bar."),
    Rule("LA007", "medium", r(r"\.(fit_transform|fit)\("),
         "A model or scaler is fitted here. If the data includes the test period, the test set leaks into training.",
         "Fit only on the training slice; call .transform on test. Use a Pipeline inside each CV fold.",
         unless=r(r"\.fit(_transform)?\(\s*(\w*(_tr|_train|_is)\b|train)")),
    Rule("LA008", "high", r(r"train_test_split\("),
         "train_test_split shuffles by default, which mixes future rows into training.",
         "Pass shuffle=False, or split by date. Better: purged walk-forward with an embargo.",
         unless=r(r"shuffle\s*=\s*False")),
    Rule("LA009", "medium", r(r"\b(KFold|StratifiedKFold|cross_val_score|cross_validate|GridSearchCV|RandomizedSearchCV)\("),
         "Plain k-fold on time series trains on the future and leaks labels across fold edges.",
         "Use purged k-fold with an embargo or walk-forward splits.",
         unless=r(r"TimeSeriesSplit|Purged|cv\s*=\s*(tscv|purged|wf)")),
    Rule("LA010", "high", r(r"KFold\([^)]*shuffle\s*=\s*True"),
         "Shuffled k-fold on time series.",
         "Never shuffle time series folds. Use purged k-fold or walk-forward."),
    Rule("LA011", "medium", r(r"\bqcut\(|\.rank\([^)]*pct\s*=\s*True"),
         "Quantile bins/ranks over the whole column use the future distribution.",
         "Rank cross-sectionally per date (groupby(date).rank) or on an expanding window."),
    Rule("LA012", "high",
         r(r"\b(signal|signals|position|positions|pos|weight|weights|w)\b[\w\[\]'\"\.]*\s*\*\s*[\w\[\]'\"\.]*\b(ret|rets|returns|return|pnl|r)\b"),
         "Signal multiplied by same-bar return. If the signal uses this bar's close, you trade on information you did not have yet.",
         "Use signal.shift(1) * returns (enter on the next bar), unless the signal is provably known before the bar opens.",
         unless=r(r"shift\(\s*1|shift\(\s*\)|lag")),
    Rule("LA013", "medium", r(r"\.(max|min|mean|std|median|quantile)\(\s*\)\s*$|\.(max|min)\(\s*\)\s*[\)\],]"),
         "Whole-series aggregate. If used for scaling, thresholds or normalization of features, it leaks the future.",
         "Compute thresholds on the training window or with expanding()/rolling().shift(1)."),
    Rule("LA014", "medium", r(r"resample\((?![^)]*label\s*=)"),
         "resample() without explicit label/closed. For intraday-to-bar aggregation, the default left label can stamp a bar with data that completes later.",
         "Pass label='right', closed='right' for bars stamped at their close, then shift if needed."),
    Rule("LA015", "medium", r(r"merge_asof\((?![^)]*direction\s*=\s*['\"]backward)"),
         "merge_asof without direction='backward' (or with forward/nearest) can join future rows.",
         "Pass direction='backward' and a tolerance; join on the time the data became *available*, not the period it describes."),
    Rule("LA016", "low", r(r"\b(auto_adjust|adj_?close|Adj Close)\b"),
         "Adjusted prices are restated after splits/dividends. Fine for returns, but price-level rules (e.g. 'close > 100') become look-ahead.",
         "Use raw prices for price-level rules and adjusted prices for returns."),
    Rule("LA017", "low", r(r"\b(sp500|s&p ?500|nasdaq100|tickers?_list|constituents)\b", ),
         "Hard-coded or current index membership. Backtesting today's constituents over history is survivorship bias.",
         "Use point-in-time constituents, including delisted names."),
    Rule("LA018", "medium", r(r"\.(iloc|loc)\[\s*-\s*1\s*\]"),
         "Last-row access. Inside a backtest loop over full data this often reads the final (future) value.",
         "Slice the data to the current timestamp before indexing."),
    Rule("LA019", "medium", r(r"(dropna|drop_duplicates)\([^)]*\)\s*$"),
         "Dropping rows on a panel can remove names that later disappear (delistings), a quiet survivorship bias.",
         "Drop per-date, never whole symbols because of future missing data."),
]


def iter_sources(path: Path):
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.suffix in (".py", ".ipynb") and ".ipynb_checkpoints" not in p.parts and "site-packages" not in p.parts:
                yield from iter_sources(p)
        return
    if path.suffix == ".ipynb":
        try:
            nb = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"warn: cannot read notebook {path}: {e}", file=sys.stderr)
            return
        for ci, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            src = cell.get("source", "")
            if isinstance(src, list):
                src = "".join(src)
            yield f"{path}#cell{ci}", src
    elif path.suffix == ".py":
        yield str(path), path.read_text(encoding="utf-8", errors="replace")


def strip_comment(line: str) -> str:
    # crude: drop text after # that is not inside quotes
    out, q = [], None
    for ch in line:
        if q:
            out.append(ch)
            if ch == q:
                q = None
        elif ch in "'\"":
            q = ch
            out.append(ch)
        elif ch == "#":
            break
        else:
            out.append(ch)
    return "".join(out)


def scan_text(label: str, text: str, min_sev: int = 0):
    findings = []
    for ln, raw in enumerate(text.splitlines(), 1):
        if "noqa: lookahead" in raw:
            continue
        line = strip_comment(raw)
        if not line.strip():
            continue
        for rule in RULES:
            if SEV_ORDER[rule.severity] < min_sev:
                continue
            if rule.pattern.search(line) and not (rule.unless and rule.unless.search(line)):
                findings.append({
                    "file": label, "line": ln, "rule": rule.id, "severity": rule.severity,
                    "code": raw.strip()[:160], "message": rule.message, "fix": rule.fix,
                })
    return findings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--min-severity", default="low", choices=list(SEV_ORDER))
    a = ap.parse_args(argv)
    min_sev = SEV_ORDER[a.min_severity]
    findings = []
    for p in a.paths:
        for label, text in iter_sources(Path(p)):
            findings.extend(scan_text(label, text, min_sev))
    findings.sort(key=lambda f: (-SEV_ORDER[f["severity"]], f["file"], f["line"]))
    if a.json:
        print(json.dumps(findings, indent=2))
    else:
        if not findings:
            print("No look-ahead patterns found. (Heuristic scan: still review signal timing by hand.)")
        for f in findings:
            print(f"[{f['severity'].upper():6}] {f['rule']} {f['file']}:{f['line']}\n    {f['code']}\n    -> {f['message']}\n    fix: {f['fix']}\n")
        counts = {s: sum(1 for f in findings if f["severity"] == s) for s in ("high", "medium", "low")}
        print(f"Summary: {counts['high']} high, {counts['medium']} medium, {counts['low']} low")
    return 1 if any(f["severity"] == "high" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
