"""A deliberately broken backtest. It reports a great Sharpe. Every bug here
is a real mistake we see in public notebooks. Run the lookahead-audit skill on
this file to watch it find them. Create the data first: python examples/make_data.py"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("examples/prices.csv", parse_dates=["date"]).set_index("date")
df = df.fillna(method="bfill")                                   # bug 1: backfill
df["ret"] = df.close.pct_change()
df["target"] = (df.ret.shift(-1) > 0).astype(int)                # label (fine)
df["z"] = (df.close - df.close.mean()) / df.close.std()          # bug 2: full-sample z-score
df["trend"] = df.close.rolling(10, center=True).mean() / df.close  # bug 3: centered window
X = StandardScaler().fit_transform(df[["z", "trend"]].dropna())  # bug 4: scaler on all data
y = df.target.loc[df[["z", "trend"]].dropna().index]
X_tr, X_te, y_tr, y_te = train_test_split(X, y)                  # bug 5: shuffled split
model = RandomForestClassifier().fit(X_tr, y_tr)
signal = pd.Series(model.predict(X), index=y.index) * 2 - 1
pnl = signal * df.ret.loc[signal.index]                          # bug 6: same-bar return
print("Sharpe:", pnl.mean() / pnl.std() * np.sqrt(252))          # bug 7: no costs
