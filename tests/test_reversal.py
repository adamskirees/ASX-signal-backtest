import numpy as np
import pandas as pd

from asx_signals.backtest.exits import risk_exit
from asx_signals.backtest.trades import simulate_trades
from asx_signals.config import Costs, StrategyConfig
from asx_signals.data.bars import adjust
from asx_signals.signals.indicators import rsi
from asx_signals.signals.strategy import build_signals
from conftest import make_daily

NO_COSTS = Costs(commission_pct=0, commission_min=0, slippage_pct=0)


def rcfg(**kw):
    base = dict(name="r", timeframe="daily", fast=20, slow=200, kind="oversold_reversal",
                reversal={"min_discount": 0.25, "lookback": 60, "quality_bars": 250})
    base.update(kw)
    return StrategyConfig(**base)


def csl_path():
    """Long uptrend, a 45% crash, then a recovery - the CSL shape."""
    up = np.linspace(100, 300, 800)
    crash = np.linspace(300, 165, 60)
    base = np.full(40, 165.0)
    recover = np.linspace(165, 290, 250)
    return np.concatenate([up, crash, base, recover])


def test_buys_the_turn_after_a_deep_fall_and_sells_back_at_the_average():
    daily = make_daily(csl_path())
    bars, sig = build_signals(daily, rcfg(), None)
    entries = np.flatnonzero(sig["long_entry"])
    assert len(entries) >= 1
    i = entries[0]
    assert 860 <= i <= 960                                # after the crash, once price turns up
    assert sig["discount"].iloc[i] < 0                    # still below the 200-day average
    assert bars["Close"].iloc[i] > sig["fast_ma"].iloc[i]  # reclaimed the 20-day
    tr = simulate_trades("CSL", bars, sig, NO_COSTS)
    assert tr.iloc[0]["ret"] > 0.2                        # bought low, sold near the average
    assert tr.iloc[0]["exit_reason"] == "signal"


def test_no_signal_without_prior_uptrend_or_deep_enough_fall():
    daily = make_daily(csl_path())
    shallow = rcfg(reversal={"min_discount": 0.60, "lookback": 60, "quality_bars": 250})
    assert build_signals(daily, shallow, None)[1]["long_entry"].sum() == 0
    # chronic decliner: same crash, but the long-term trend before it was down
    falling = np.concatenate([np.linspace(600, 300, 800), csl_path()[800:]])
    assert build_signals(make_daily(falling), rcfg(), None)[1]["long_entry"].sum() == 0
    no_quality = rcfg(reversal={"min_discount": 0.25, "lookback": 60, "quality_bars": 0})
    assert build_signals(make_daily(falling), no_quality, None)[1]["long_entry"].sum() >= 1


def test_reversal_no_lookahead():
    rng = np.random.default_rng(4)
    prices = csl_path() * np.exp(np.cumsum(rng.normal(0, 0.01, len(csl_path()))))
    daily = make_daily(prices)
    c = rcfg(reversal={"min_discount": 0.2, "lookback": 60, "quality_bars": 250, "trigger": "either"})
    _, full = build_signals(daily, c, None)
    for cut in (870, 905, 1003):
        as_of = daily.index[cut]
        _, part = build_signals(daily, c, as_of)
        pd.testing.assert_frame_equal(part[["long_entry", "long_exit"]], full[["long_entry", "long_exit"]].loc[:as_of])


def test_stop_loss_trailing_and_time_exits():
    assert risk_exit(84, 100, 100, 5, {"stop_loss_pct": 0.15}) == "stop loss"
    assert risk_exit(90, 100, 100, 5, {"stop_loss_pct": 0.15}) is None
    assert risk_exit(120, 100, 150, 5, {"trailing_stop_pct": 0.2}) == "trailing stop"
    assert risk_exit(100, 100, 100, 250, {"max_hold_bars": 250}) == "time limit"
    # the crash keeps going after entry: the stop gets us out
    prices = np.concatenate([csl_path()[:930], np.linspace(csl_path()[929], 60, 200)])
    daily = make_daily(prices)
    c = rcfg(exits={"stop_loss_pct": 0.15})
    bars, sig = build_signals(daily, c, None)
    tr = simulate_trades("X", bars, sig, NO_COSTS, exits=c.exits)
    assert len(tr) >= 1 and tr.iloc[0]["exit_reason"] == "stop loss"
    assert -0.20 < tr.iloc[0]["ret"] < -0.14


def test_rsi_bounds():
    r = rsi(pd.Series(np.concatenate([np.linspace(10, 20, 50), np.linspace(20, 5, 50)])))
    assert r.dropna().between(0, 100).all()
    assert r.iloc[49] > 90 and r.iloc[-1] < 10
