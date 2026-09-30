"""Walk-forward strategy selection: an honest, out-of-sample track record.

Each candidate strategy (named strategies plus a parameter grid) is simulated once as a
25-slot portfolio. Then, for every year Y from `start_year`:

    1. score every candidate on its returns in the `lookback_years` before Y (or all years
       before Y if lookback_years is 0) - data from Y onwards is never looked at
    2. pick the best-scoring candidate
    3. take that candidate's actual returns during Y (minus `switch_cost` if the pick changed)

Chaining the chosen years gives the walk-forward equity curve: what you would have earned if
each January you had picked "the best strategy so far" and traded it for a year. Comparing it
with the index and with sticking to any single strategy shows whether the selection process
itself adds value, or whether past winners simply stop winning.

This is safe because every candidate's signals are causal (tested): its returns in year Y
come from decisions that only used data up to each day.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import StrategyConfig

HOLD_INDEX = "HOLD_INDEX"


def _set_dotted(cfg: StrategyConfig, key: str, value) -> None:
    parts = key.split(".")
    if len(parts) == 1:
        setattr(cfg, key, value)
        return
    target = getattr(cfg, parts[0])
    for p in parts[1:-1]:
        target = target.setdefault(p, {})
    target[parts[-1]] = value


def expand_candidates(strategies: dict[str, StrategyConfig], family: dict) -> list[StrategyConfig]:
    """Named strategies + every combination in each grid. Duplicates (same settings) are dropped."""
    out: list[StrategyConfig] = [strategies[n] for n in family.get("candidates", [])]
    for grid in family.get("grids", []):
        base = strategies[grid["base"]]
        keys = list(grid["vary"])
        for combo in itertools.product(*(grid["vary"][k] for k in keys)):
            c = copy.deepcopy(base)
            for k, v in zip(keys, combo):
                _set_dotted(c, k, v)
            if c.fast >= c.slow:
                continue
            short = ",".join(f"{k.split('.')[-2] + '.' if '.' in k else ''}{k.split('.')[-1]}={v}" for k, v in zip(keys, combo))
            c.name = f"{grid['base']}[{short}]"
            c.__post_init__()
            out.append(c)
    seen, unique = set(), []
    for c in out:
        key = (c.kind, c.timeframe, c.fast, c.slow, c.ma_type, c.slope_bars, c.min_turnover, c.entry,
               repr(sorted(c.filters.items())), repr(sorted(c.reversal.items())), repr(sorted(c.exits.items())),
               tuple(c.combine))
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def to_weekly_returns(equity: pd.Series) -> pd.Series:
    """Weekly (Friday) returns, so daily and weekly strategies can be compared on one clock."""
    return equity.resample("W-FRI").last().dropna().pct_change().dropna()


def _score(r: pd.Series, how: str) -> float:
    if len(r) < 26:
        return -np.inf
    ann_ret = (1 + r).prod() ** (52 / len(r)) - 1
    vol = r.std() * np.sqrt(52)
    if how == "sharpe":
        return ann_ret / vol if vol > 0 else -np.inf
    if how == "cagr":
        return ann_ret
    if how == "calmar":
        eq = (1 + r).cumprod()
        dd = (eq / eq.cummax() - 1).min()
        return ann_ret / abs(dd) if dd < 0 else np.inf
    raise ValueError(f"unknown score {how!r}")


@dataclass
class WalkForwardResult:
    selections: pd.DataFrame     # one row per year
    returns: pd.Series           # weekly out-of-sample returns of the walk-forward portfolio
    summary: pd.DataFrame        # walk-forward vs index vs every fixed candidate, same period


def walk_forward(weekly_returns: dict[str, pd.Series], benchmark: pd.Series | None, start_year: int,
                 lookback_years: int = 5, score: str = "sharpe", switch_cost: float = 0.004,
                 min_history_years: float = 3.0, include_index: bool = True) -> WalkForwardResult:
    rets = dict(weekly_returns)
    bench_r = to_weekly_returns(benchmark) if benchmark is not None else None
    if include_index and bench_r is not None:
        rets[HOLD_INDEX] = bench_r
    panel = pd.DataFrame(rets).sort_index()
    last_year = panel.index[-1].year

    rows, oos, prev = [], [], None
    for year in range(start_year, last_year + 1):
        y0, y1 = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        lo = y0 - pd.DateOffset(years=lookback_years) if lookback_years else panel.index[0]
        insample = panel[(panel.index >= lo) & (panel.index < y0)]
        need = int(52 * min_history_years)
        scores = {c: _score(insample[c].dropna(), score) for c in panel if insample[c].notna().sum() >= need}
        if not scores:
            continue
        pick = max(scores, key=scores.get)
        year_r = panel[(panel.index >= y0) & (panel.index < y1)]
        r = year_r[pick].fillna(0.0).copy()
        if len(r) == 0:
            continue
        if prev is not None and pick != prev:
            r.iloc[0] -= switch_cost
        oos.append(r)
        yr_total = year_r.apply(lambda s: (1 + s.dropna()).prod() - 1)
        valid = yr_total[[c for c in scores]]
        rows.append({
            "year": year, "chosen": pick, "in_sample_score": scores[pick],
            "oos_return": (1 + r).prod() - 1,
            "index_return": yr_total.get(HOLD_INDEX, np.nan) if HOLD_INDEX in yr_total else np.nan,
            "median_candidate": valid.median(),
            "best_candidate": valid.idxmax(), "best_return": valid.max(),
            "chosen_rank": int((valid > valid[pick]).sum()) + 1, "n_candidates": len(valid),
            "switched": prev is not None and pick != prev,
        })
        prev = pick

    selections = pd.DataFrame(rows)
    wf = pd.concat(oos) if oos else pd.Series(dtype=float)
    return WalkForwardResult(selections, wf, _compare(wf, panel))


def _stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 2:
        return {}
    eq = (1 + r).cumprod()
    years = len(r) / 52
    vol = r.std() * np.sqrt(52)
    cagr = eq.iloc[-1] ** (1 / years) - 1
    return {"cagr": cagr, "max_drawdown": (eq / eq.cummax() - 1).min(), "volatility": vol,
            "sharpe": cagr / vol if vol > 0 else np.nan, "total_return": eq.iloc[-1] - 1}


def _compare(wf: pd.Series, panel: pd.DataFrame) -> pd.DataFrame:
    if wf.empty:
        return pd.DataFrame()
    span = panel.loc[wf.index.min():wf.index.max()]
    rows = [{"series": "WALK-FORWARD", **_stats(wf)}]
    for c in span:
        if span[c].notna().mean() > 0.95:  # only candidates that existed for the whole period
            rows.append({"series": c, **_stats(span[c].fillna(0))})
    out = pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
    out.insert(0, "rank_by_sharpe", range(1, len(out) + 1))
    return out
