import numpy as np
import pandas as pd

from asx_signals.config import StrategyConfig
from asx_signals.data.bars import adjust
from asx_signals.signals.filters import align_to, market_trend, volume_surge, weekly_trend
from asx_signals.signals.strategy import build_signals
from conftest import make_daily


def cfg(**kw):
    base = dict(name="t", timeframe="daily", fast=5, slow=20, ma_type="sma")
    base.update(kw)
    return StrategyConfig(**base)


def test_weekly_value_only_visible_from_its_friday_close():
    days = pd.bdate_range("2024-01-01", "2024-01-19")           # Mon 1 Jan .. Fri 19 Jan
    weekly = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2024-01-05", "2024-01-12", "2024-01-19"]))
    out = align_to(days, weekly)
    assert np.isnan(out["2024-01-04"])                          # Thu of week 1: week not finished yet
    assert out["2024-01-05"] == 1.0                             # Fri close: week 1 known
    assert out["2024-01-10"] == 1.0                             # Wed of week 2 still sees week 1
    assert out["2024-01-12"] == 2.0


def test_filters_have_no_lookahead():
    rng = np.random.default_rng(3)
    daily = make_daily(10 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, 1500))), volume=2e6)
    bench = make_daily(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, 1500))), volume=1e9)
    c = cfg(filters={"weekly_trend": {"fast": 4, "slow": 12, "within_weeks": 8, "exit": True},
                     "market_trend": {"ma_weeks": 10}, "relative_strength": {"bars": 30},
                     "volume": {"mult": 1.2, "bars": 10}})
    _, full = build_signals(daily, c, None, bench)
    cols = ["long_entry", "long_exit"] + [x for x in full.columns if x.startswith("f_")]
    for cut in (400, 777, 1203):  # includes mid-week cut points
        as_of = daily.index[cut]
        _, part = build_signals(daily, c, as_of, bench)
        pd.testing.assert_frame_equal(part[cols], full[cols].loc[:as_of])


def test_weekly_trend_gates_daily_entries():
    # long downtrend with short bounces: daily crosses up, weekly trend still down -> blocked
    prices = np.concatenate([np.linspace(40, 10, 500)] + [np.linspace(10, 11, 10), np.linspace(11, 9.5, 40)] * 3)
    daily = make_daily(prices)
    _, loose = build_signals(daily, cfg(), None)
    _, strict = build_signals(daily, cfg(filters={"weekly_trend": {"fast": 10, "slow": 40}}), None)
    assert loose["long_entry"].sum() >= 1
    assert strict["long_entry"].sum() == 0
    assert (strict["cross_entry"] == loose["long_entry"]).all()  # unfiltered crosses kept for reporting


def test_recent_weekly_cross_window():
    prices = np.concatenate([np.linspace(20, 10, 300), np.linspace(10, 30, 400)])
    bars = adjust(make_daily(prices))
    now, _ = weekly_trend(bars, bars.index, fast=4, slow=12, within_weeks=0)
    recent, _ = weekly_trend(bars, bars.index, fast=4, slow=12, within_weeks=6)
    assert recent.sum() > 0
    assert recent.sum() < now.sum()          # only the first 6 weeks after the cross
    assert not (recent & ~now).any()


def test_weekly_exit_fires_once_per_weekly_death_cross():
    prices = np.concatenate([np.linspace(10, 30, 400), np.linspace(30, 10, 400)])
    bars = adjust(make_daily(prices))
    _, down = weekly_trend(bars, bars.index, fast=4, slow=12)
    assert down.sum() == 1


def test_market_trend_and_volume():
    idx_up = adjust(make_daily(np.linspace(100, 200, 400)))
    assert market_trend(idx_up, idx_up.index, ma_weeks=10).iloc[-1]
    idx_dn = adjust(make_daily(np.linspace(200, 100, 400)))
    assert not market_trend(idx_dn, idx_dn.index, ma_weeks=10).iloc[-1]
    assert market_trend(idx_dn, idx_dn.index, ma_weeks=10, below=True).iloc[-1]
    assert not market_trend(idx_up, idx_up.index, ma_weeks=10, below=True).iloc[-1]
    bars = adjust(make_daily(np.full(30, 10.0)))
    bars.iloc[-1, bars.columns.get_loc("Volume")] *= 3
    v = volume_surge(bars, 2.0, 10)
    assert v.iloc[-1] and not v.iloc[-2]


def test_unknown_filter_rejected():
    import pytest
    with pytest.raises(ValueError):
        build_signals(make_daily(np.linspace(10, 20, 100)), cfg(filters={"moon_phase": {}}), None)


def test_state_entry_buys_when_weekly_turns_up_after_daily():
    # gentle long recovery: the fast daily cross comes first, the slow weekly cross weeks later
    prices = np.concatenate([np.linspace(30, 10, 500), np.linspace(10, 25, 500)])
    daily = make_daily(prices)
    wk = {"weekly_trend": {"fast": 10, "slow": 40}}
    _, cross_mode = build_signals(daily, cfg(filters=wk), None)
    _, state_mode = build_signals(daily, cfg(filters=wk, entry="state"), None)
    assert cross_mode["long_entry"].sum() == 0          # daily crossed while weekly was still down
    assert state_mode["long_entry"].sum() == 1
    i = int(np.flatnonzero(state_mode["long_entry"])[0])
    assert state_mode["f_weekly_trend"].iloc[i] and not state_mode["f_weekly_trend"].iloc[i - 1]
    assert state_mode["state"].iloc[i - 1] == 1          # daily was already up


def test_state_entry_no_lookahead():
    rng = np.random.default_rng(11)
    daily = make_daily(10 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, 1500))))
    bench = make_daily(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, 1500))))
    c = cfg(entry="state", filters={"weekly_trend": {"fast": 4, "slow": 12, "within_weeks": 8},
                                    "market_trend": {"ma_weeks": 10}})
    _, full = build_signals(daily, c, None, bench)
    for cut in (500, 901, 1333):
        as_of = daily.index[cut]
        _, part = build_signals(daily, c, as_of, bench)
        pd.testing.assert_series_equal(part["long_entry"], full["long_entry"].loc[:as_of])


def test_momentum_cap_blocks_blow_off_entries():
    # quiet base, then a 5x run-up (+400% in ~6 months), a dip and a re-cross: capped at +300%, it's skipped
    prices = np.concatenate([np.full(300, 1.0), np.linspace(1, 5, 60), np.linspace(5, 4, 20), np.linspace(4, 4.6, 20)])
    daily = make_daily(prices)
    _, free = build_signals(daily, cfg(), None)
    _, capped = build_signals(daily, cfg(filters={"momentum_cap": {"max": 3.0}}), None)
    late = free.index[370:]
    assert free.loc[late, "long_entry"].sum() >= 1
    assert capped.loc[late, "long_entry"].sum() == 0
    assert capped["long_entry"].sum() < free["long_entry"].sum()
    import pytest
    with pytest.raises(ValueError):
        build_signals(daily, cfg(filters={"momentum_cap": {}}), None)
