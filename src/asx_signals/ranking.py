"""Ranking: when more stocks signal BUY than there are free slots, which ones get bought?

Each stock gets a score between 0 and 1: a weighted average of its percentile rank across the
whole watchlist on each ingredient. Settings live under `ranking:` in config/strategies.yaml:

    weights:
      momentum: 1.0        # 6-month price return (126 daily bars / 26 weekly bars)
      fundamentals: 0.0    # your own score from fundamentals_file (0 = ignored)
    fundamentals_file: config/fundamentals.csv

Percentiles make ingredients with different scales comparable: a stock in the top 10% for
momentum scores 0.9 on that ingredient whether its 6-month return was +15% or +60%. If an
ingredient is missing for a stock (e.g. no fundamentals score yet), the score is the weighted
average of the ingredients it does have.

FUNDAMENTALS FILE (point-in-time, so backtests can use it without looking ahead):

    date,ticker,score
    2026-09-30,CBA.AX,72
    2026-09-30,BHP.AX,65
    2026-12-31,CBA.AX,70

Any scale works for `score` (higher = better); only the order within each date matters. A
score applies from its `date` until the next row for that ticker. Backtest dates before a
ticker's first row have no fundamentals score, so momentum decides on its own there.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULTS = {"weights": {"momentum": 1.0, "fundamentals": 0.0},
            "momentum_bars": {"daily": 126, "weekly": 26},
            "fundamentals_file": "config/fundamentals.csv"}


def settings(raw: dict | None) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in (raw or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    unknown = set(out["weights"]) - {"momentum", "fundamentals"}
    if unknown:
        raise ValueError(f"ranking.weights: unknown ingredients {sorted(unknown)}")
    return out


def load_fundamentals(path: Path | str | None) -> pd.DataFrame:
    if not path or not Path(path).exists():
        return pd.DataFrame(columns=["date", "ticker", "score"])
    f = pd.read_csv(path, comment="#")
    missing = {"date", "ticker", "score"} - set(f.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)} (need date,ticker,score)")
    f["date"] = pd.to_datetime(f["date"])
    f["ticker"] = f["ticker"].str.strip().str.upper()
    return f.dropna(subset=["score"]).sort_values("date")


def fundamentals_panel(fund: pd.DataFrame, index: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """date x ticker: the latest score dated on or before each date (never a future one)."""
    if fund.empty:
        return pd.DataFrame(np.nan, index=index, columns=tickers)
    wide = fund.pivot_table(index="date", columns="ticker", values="score", aggfunc="last")
    wide = wide.reindex(columns=tickers)
    return wide.reindex(wide.index.union(index)).ffill().reindex(index)


def momentum_panel(closes: pd.DataFrame, bars: int) -> pd.DataFrame:
    c = closes.ffill()
    return c / c.shift(bars) - 1


def composite(ingredients: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    """Weighted average of each ingredient's cross-sectional percentile (0..1, higher = better)."""
    num = den = None
    for name, panel in ingredients.items():
        w = float(weights.get(name, 0) or 0)
        if w == 0:
            continue
        pct = panel.rank(axis=1, pct=True)
        has = pct.notna()
        add = pct.fillna(0) * w
        num = add if num is None else num + add
        den = has * w if den is None else den + has * w
    if num is None:
        raise ValueError("ranking: all weights are zero")
    return num / den.replace(0, np.nan)


def rank_panel(closes: pd.DataFrame, timeframe: str, cfg: dict) -> pd.DataFrame:
    """Score panel for a backtest (aligned with `closes`)."""
    ing = {"momentum": momentum_panel(closes, int(cfg["momentum_bars"][timeframe]))}
    if cfg["weights"].get("fundamentals"):
        fund = load_fundamentals(_resolve(cfg["fundamentals_file"]))
        ing["fundamentals"] = fundamentals_panel(fund, closes.index, list(closes.columns))
    return composite(ing, cfg["weights"])


def snapshot(closes: dict[str, pd.Series], timeframe: str, cfg: dict, as_of: pd.Timestamp) -> pd.DataFrame:
    """Live scores for every ticker on the latest bar: momentum, fundamentals, combined score."""
    if not closes:
        return pd.DataFrame(columns=["momentum", "fundamentals", "score"])
    panel = pd.DataFrame(closes).sort_index()
    panel = panel[panel.index <= as_of]
    mom = momentum_panel(panel, int(cfg["momentum_bars"][timeframe])).iloc[[-1]]
    fund_raw = load_fundamentals(_resolve(cfg["fundamentals_file"]))
    fund = fundamentals_panel(fund_raw, mom.index, list(panel.columns))
    ing = {"momentum": mom, "fundamentals": fund}
    weights = dict(cfg["weights"])
    if fund.notna().sum().sum() == 0:
        weights["fundamentals"] = 0
    score = composite(ing, weights)
    return pd.DataFrame({"momentum": mom.iloc[0], "fundamentals": fund.iloc[0], "score": score.iloc[0]})


def _resolve(path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    from .config import CONFIG_DIR
    return CONFIG_DIR.parent / p
