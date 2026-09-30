import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_daily(prices, start="2015-01-05", volume=1_000_000, div_factor=None) -> pd.DataFrame:
    """Daily OHLCV on business days from a close-price path. Open = previous close."""
    prices = np.asarray(prices, dtype=float)
    idx = pd.bdate_range(start, periods=len(prices))
    opens = np.concatenate([[prices[0]], prices[:-1]])
    df = pd.DataFrame({"Open": opens, "High": np.maximum(opens, prices) * 1.01,
                       "Low": np.minimum(opens, prices) * 0.99, "Close": prices,
                       "Volume": float(volume)}, index=idx)
    df["AdjClose"] = df["Close"] * (div_factor if div_factor is not None else 1.0)
    df.index.name = "Date"
    return df


def v_shape(n_down=300, n_up=300, top=20.0, bottom=10.0):
    """Falls then rises: a death-cross regime followed by exactly one golden cross."""
    return np.concatenate([np.linspace(top, bottom, n_down), np.linspace(bottom, top * 1.5, n_up)])
