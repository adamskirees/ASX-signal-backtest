import numpy as np
import pandas as pd

from asx_signals.config import StrategyConfig
from asx_signals.data.bars import adjust, make_bars
from asx_signals.signals.golden_cross import golden_cross
from conftest import make_daily, v_shape


def cfg(**kw):
    base = dict(name="t", timeframe="daily", fast=5, slow=20, ma_type="sma")
    base.update(kw)
    return StrategyConfig(**base)


def test_single_golden_cross_on_v_shape():
    bars = adjust(make_daily(v_shape()))
    sig = golden_cross(bars, cfg())
    assert (sig["cross"] == 1).sum() == 1
    assert (sig["cross"] == -1).sum() == 0  # the start (warm-up) is never counted as a cross
    i = int(np.flatnonzero(sig["cross"] == 1)[0])
    assert sig["fast_ma"].iloc[i] > sig["slow_ma"].iloc[i]
    assert sig["fast_ma"].iloc[i - 1] <= sig["slow_ma"].iloc[i - 1]


def test_death_cross_and_sell_signal():
    prices = np.concatenate([np.linspace(10, 20, 200), np.linspace(20, 8, 200)])
    sig = golden_cross(adjust(make_daily(prices)), cfg())
    assert (sig["cross"] == -1).sum() == 1
    assert sig["long_exit"].sum() == 1
    assert sig["short_entry"].sum() == 0  # shorts disabled by default


def test_no_lookahead_signals_unchanged_when_future_removed():
    rng = np.random.default_rng(0)
    prices = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, 800)))
    bars = adjust(make_daily(prices))
    full = golden_cross(bars, cfg(slope_bars=3))
    for cut in (300, 450, 799):
        part = golden_cross(bars.iloc[:cut], cfg(slope_bars=3))
        cols = ["state", "cross", "long_entry", "long_exit"]
        pd.testing.assert_frame_equal(part[cols], full[cols].iloc[:cut])


def test_slope_filter_blocks_entry_when_slow_ma_falling():
    # sharp bounce inside a long downtrend: fast crosses up while slow MA still falls
    prices = np.concatenate([np.linspace(30, 10, 300), np.linspace(10, 14, 15), np.linspace(14, 9, 100)])
    bars = adjust(make_daily(prices))
    loose = golden_cross(bars, cfg(slow=100))
    strict = golden_cross(bars, cfg(slow=100, slope_bars=5))
    assert loose["long_entry"].sum() >= 1
    assert strict["long_entry"].sum() == 0


def test_liquidity_filter():
    bars = adjust(make_daily(v_shape(), volume=1000))  # ~$15k/day turnover
    assert golden_cross(bars, cfg(min_turnover=500_000))["long_entry"].sum() == 0
    assert golden_cross(bars, cfg(min_turnover=10_000))["long_entry"].sum() == 1


def test_weekly_bars_only_include_completed_weeks():
    daily = make_daily(np.linspace(10, 20, 30), start="2024-01-01")  # Mon 1 Jan .. Fri 9 Feb
    wed = pd.Timestamp("2024-02-07")
    weekly = make_bars(daily, "weekly", as_of=wed)
    assert weekly.index[-1] == pd.Timestamp("2024-02-02")  # current week not finished yet
    sat = pd.Timestamp("2024-02-10")
    weekly = make_bars(daily, "weekly", as_of=sat)
    assert weekly.index[-1] == pd.Timestamp("2024-02-09")
    wk = weekly.loc["2024-01-05"]
    first_week = daily.loc["2024-01-01":"2024-01-05"]
    assert wk["Open"] == first_week["Open"].iloc[0] and wk["Close"] == first_week["Close"].iloc[-1]
    assert wk["High"] == first_week["High"].max() and wk["Volume"] == first_week["Volume"].sum()


def test_dividend_adjustment_scales_ohlc():
    daily = make_daily(np.full(10, 10.0), div_factor=0.9)
    adj = adjust(daily)
    assert np.allclose(adj["Close"], 9.0) and np.allclose(adj["Open"], 9.0)
    assert np.allclose(adj["Volume"], daily["Volume"])


def test_ema_option_runs():
    sig = golden_cross(adjust(make_daily(v_shape())), cfg(ma_type="ema"))
    assert (sig["cross"] == 1).sum() == 1
