import numpy as np
import pandas as pd

from asx_signals.backtest.events import forward_returns, summarise_events
from asx_signals.backtest.trades import simulate_trades, summarise_trades
from asx_signals.config import Costs, StrategyConfig
from asx_signals.data.bars import adjust
from asx_signals.signals.golden_cross import golden_cross
from conftest import make_daily, v_shape

CFG = StrategyConfig(name="t", timeframe="daily", fast=5, slow=20)
NO_COSTS = Costs(commission_pct=0, commission_min=0, slippage_pct=0)


def test_trade_enters_at_next_open_and_is_marked_open():
    bars = adjust(make_daily(v_shape()))
    sig = golden_cross(bars, CFG)
    tr = simulate_trades("X", bars, sig, NO_COSTS)
    assert len(tr) == 1
    t = tr.iloc[0]
    i = int(np.flatnonzero(sig["long_entry"])[0])
    assert t["entry_date"] == bars.index[i + 1]
    assert t["entry_price"] == bars["Open"].iloc[i + 1]
    assert bool(t["open"])
    assert np.isclose(t["ret"], bars["Close"].iloc[-1] / t["entry_price"] - 1)


def test_round_trip_costs_reduce_return():
    prices = np.concatenate([np.linspace(20, 10, 150), np.linspace(10, 20, 150), np.linspace(20, 5, 150)])
    bars = adjust(make_daily(prices))
    sig = golden_cross(bars, CFG)
    free = simulate_trades("X", bars, sig, NO_COSTS)
    costed = simulate_trades("X", bars, sig, Costs(commission_pct=0.001, commission_min=6, slippage_pct=0.001))
    closed_free, closed_cost = free[~free["open"]], costed[~costed["open"]]
    assert len(closed_free) == 1
    assert closed_cost["ret"].iloc[0] < closed_free["ret"].iloc[0]
    s = summarise_trades(costed, "2016-01-01")
    assert s.loc[s["period"] == "all", "trades"].iloc[0] == 1


def test_short_trades_when_enabled():
    prices = np.concatenate([np.linspace(10, 20, 200), np.linspace(20, 8, 200), np.linspace(8, 16, 200)])
    bars = adjust(make_daily(prices))
    cfg = StrategyConfig(name="t", timeframe="daily", fast=5, slow=20, allow_short=True)
    tr = simulate_trades("X", bars, golden_cross(bars, cfg), NO_COSTS, allow_short=True)
    shorts = tr[tr["side"] == "short"]
    assert len(shorts) == 1 and shorts["ret"].iloc[0] > 0  # price fell while short


def test_forward_returns_and_excess():
    bars = adjust(make_daily(v_shape()))
    bench = adjust(make_daily(np.full(600, 100.0)))  # flat index -> excess == raw return
    sig = golden_cross(bars, CFG)
    ev = forward_returns("X", bars, sig["long_entry"], [5, 20, 10_000], bench)
    assert len(ev) == 1
    i = int(np.flatnonzero(sig["long_entry"])[0])
    expected = bars["Close"].iloc[i + 5] / bars["Open"].iloc[i + 1] - 1
    assert np.isclose(ev["ret_5"].iloc[0], expected)
    assert np.isclose(ev["excess_5"].iloc[0], expected)
    assert np.isnan(ev["ret_10000"].iloc[0])  # horizon beyond the data is left blank
    summary = summarise_events(ev, [5, 20], "2020-01-01")
    assert set(summary["period"]) == {"all", "train (<2020-01-01)", "test (>=2020-01-01)"}
