"""Generate the synthetic example data used by the demos (no downloads needed).

    python examples/make_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).parent
rng = np.random.default_rng(7)
d = pd.bdate_range("2018-01-01", periods=1500)
px = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, 1500)))
o = px * np.exp(rng.normal(0, 0.003, 1500))
pd.DataFrame({"date": d, "open": o, "high": np.maximum(o, px) * 1.005, "low": np.minimum(o, px) * 0.995,
              "close": px, "volume": rng.integers(100_000, 1_000_000, 1500)}).to_csv(out / "prices.csv", index=False)
pd.DataFrame({"date": d, "ret": rng.normal(0.0004, 0.01, 1500)}).to_csv(out / "strategy_returns.csv", index=False)
print("wrote examples/prices.csv and examples/strategy_returns.csv")
