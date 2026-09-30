import numpy as np
import pandas as pd

from asx_signals.backtest.walkforward import HOLD_INDEX, expand_candidates, walk_forward
from asx_signals.config import StrategyConfig

IDX = pd.date_range("2008-01-04", "2020-12-25", freq="W-FRI")


def regime_returns(good_until: int | None = None, good_from: int | None = None, seed=0) -> pd.Series:
    """Weekly returns: +0.4%/wk (low noise) in 'good' years, -0.2%/wk otherwise."""
    rng = np.random.default_rng(seed)
    good = np.ones(len(IDX), dtype=bool)
    if good_until:
        good &= IDX.year < good_until
    if good_from:
        good &= IDX.year >= good_from
    return pd.Series(np.where(good, 0.004, -0.002) + rng.normal(0, 0.005, len(IDX)), index=IDX)


def test_picks_past_winner_and_uses_its_actual_future_returns():
    rets = {"A": regime_returns(good_until=2015, seed=1), "B": regime_returns(good_from=2015, seed=2)}
    res = walk_forward(rets, None, start_year=2013, lookback_years=3, switch_cost=0.0, min_history_years=2)
    sel = res.selections.set_index("year")
    assert sel.loc[2013, "chosen"] == "A" and sel.loc[2014, "chosen"] == "A"
    assert sel.loc[2015, "chosen"] == "A"        # 2015 decided on 2012-14, when A was still winning
    assert sel.loc[2015, "oos_return"] < 0       # ...and it pays for it
    assert sel.loc[2018, "chosen"] == "B"        # after enough bad years the pick changes
    y = res.returns[res.returns.index.year == 2015]
    assert np.allclose(y.values, rets["A"][rets["A"].index.year == 2015].values)


def test_future_data_cannot_change_past_picks():
    rets = {"A": regime_returns(good_until=2015, seed=1), "B": regime_returns(good_from=2015, seed=2)}
    base = walk_forward(rets, None, 2013, 3, min_history_years=2).selections.set_index("year")["chosen"]
    tampered = {k: v.copy() for k, v in rets.items()}
    tampered["B"][tampered["B"].index.year >= 2017] = 0.05   # B becomes amazing from 2017 on
    after = walk_forward(tampered, None, 2013, 3, min_history_years=2).selections.set_index("year")["chosen"]
    assert (base.loc[:2017] == after.loc[:2017]).all()


def test_switch_cost_and_index_candidate():
    rets = {"A": regime_returns(good_until=2014, seed=1), "B": regime_returns(good_from=2014, seed=2)}
    bench = pd.Series(100 * np.cumprod(1 + np.random.default_rng(5).normal(0.001, 0.02, len(IDX))), index=IDX)
    free = walk_forward(rets, bench, 2012, 2, switch_cost=0.0, min_history_years=1.5)
    costly = walk_forward(rets, bench, 2012, 2, switch_cost=0.01, min_history_years=1.5)
    switches = int(costly.selections["switched"].sum())
    assert switches >= 1
    assert (1 + costly.returns).prod() < (1 + free.returns).prod()
    assert HOLD_INDEX in set(free.summary["series"]) and "WALK-FORWARD" in set(free.summary["series"])


def test_expand_candidates_grid():
    base = StrategyConfig(name="b", timeframe="daily", fast=20, slow=50, filters={"weekly_trend": {"fast": 10, "slow": 40}})
    strategies = {"b": base, "other": StrategyConfig(name="other", timeframe="weekly", fast=10, slow=40)}
    fam = {"candidates": ["other", "b"],
           "grids": [{"base": "b", "vary": {"fast": [10, 20, 60], "slow": [50],
                                            "filters.weekly_trend.slow": [40, 60]}}]}
    c = expand_candidates(strategies, fam)
    names = [x.name for x in c]
    # 3x1x2 = 6 combos, minus fast=60>=slow=50 (2), minus fast=20/slow=40 duplicate of "b" = 3 new + 2 named
    assert len(c) == 5, names
    assert "b[fast=10,slow=50,weekly_trend.slow=60]" in names
    assert base.filters["weekly_trend"]["slow"] == 40      # base not mutated


def test_combos_with_different_members_are_not_deduplicated():
    a = StrategyConfig(name="a", timeframe="daily", fast=20, slow=50)
    b = StrategyConfig(name="b", timeframe="weekly", fast=10, slow=40)
    c1 = StrategyConfig(name="c1", timeframe="daily", kind="combo", combine=["a", "b"])
    c2 = StrategyConfig(name="c2", timeframe="daily", kind="combo", combine=["b", "a"])
    out = expand_candidates({"a": a, "b": b, "c1": c1, "c2": c2}, {"candidates": ["c1", "c2"]})
    assert [c.name for c in out] == ["c1", "c2"]
