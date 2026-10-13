import numpy as np
import pandas as pd

from asx_signals.config import StrategyConfig
from asx_signals.data.bars import adjust
from asx_signals.data.store import DataStore
from asx_signals.live.levels import cross_level, exit_plan, summary
from asx_signals.live.scan import format_report, scan
from asx_signals.signals.golden_cross import golden_cross
from asx_signals.signals.indicators import moving_average
from conftest import make_daily, v_shape


def _uptrend(n=200, seed=1, drift=0.0005):
    rng = np.random.default_rng(seed)
    return pd.Series(10 * np.exp(np.cumsum(drift + 0.01 * rng.standard_normal(n))),
                     index=pd.bdate_range("2024-01-01", periods=n))


def _crossed(series, fast, slow, kind):
    f, s = moving_average(series, fast, kind).iloc[-1], moving_average(series, slow, kind).iloc[-1]
    return f < s


def test_cross_level_is_exact_for_ema_and_sma():
    c = _uptrend(seed=4)
    for kind in ("ema", "sma"):
        lvl = cross_level(c, 20, 50, kind)
        assert lvl is not None
        nxt = c.index[-1] + pd.offsets.BDay()
        just_below = pd.concat([c, pd.Series([lvl * 0.999], index=[nxt])])
        just_above = pd.concat([c, pd.Series([lvl * 1.001], index=[nxt])])
        assert _crossed(just_below, 20, 50, kind), kind
        assert not _crossed(just_above, 20, 50, kind), kind


def test_cross_level_none_when_already_below():
    down = pd.Series(np.linspace(20, 10, 120), index=pd.bdate_range("2024-01-01", periods=120))
    assert cross_level(down, 20, 50, "ema") is None


def test_exit_plan_picks_the_first_rule_hit():
    cfg = StrategyConfig(name="r", timeframe="daily", fast=20, slow=200, kind="oversold_reversal",
                         reversal={"min_discount": 0.25, "target_pct": None},
                         exits={"stop_loss_pct": 0.15, "trailing_stop_pct": 0.20})
    idx = pd.bdate_range("2026-01-01", periods=5)
    bars = pd.DataFrame({"Close": [4.0, 4.2, 5.0, 6.0, 5.8]}, index=idx)
    # just bought at 4.0: trailing stop not active yet -> stop loss at 3.40
    p = exit_plan(cfg, bars.iloc[:1], 4.0, idx[0])
    assert p.rule == "stop loss" and abs(p.price - 3.40) < 1e-9
    # peak close 6.0 -> trailing stop 4.80 is now above the 3.40 stop loss
    p = exit_plan(cfg, bars, 4.0, idx[0])
    assert p.rule == "trailing stop" and abs(p.price - 4.80) < 1e-9
    assert "20% trailing stop" in p.summary and "15% stop loss" in p.summary


def test_buy_alert_has_shares_and_exit_price(tmp_path):
    daily = make_daily(v_shape())
    cfg = StrategyConfig(name="t", timeframe="daily", fast=5, slow=20)
    i = int(np.flatnonzero(golden_cross(adjust(daily), cfg)["cross"] == 1)[0])
    store = DataStore(tmp_path)
    store.save("AAA.AX", daily.iloc[: i + 1])
    alerts, _ = scan(store, ["AAA.AX"], cfg, daily.index[i], held={}, trade_size=10_000)
    a = alerts[0]
    assert a.action == "BUY" and a.shares == int(10_000 // a.close)
    assert a.sell_below is not None and a.sell_below < a.close and "cross" in a.sell_rule
    title, body = format_report(cfg, alerts, daily.index[i], 1, 0, 25)
    assert "shares" in body and "sells if next close <" in body and "Sells when the 5-day avg" in body


def test_blocked_signal_says_why(tmp_path):
    daily = make_daily(v_shape(), volume=1_000)          # ~$15k/day: far too thin
    cfg = StrategyConfig(name="t", timeframe="daily", fast=5, slow=20, min_turnover=500_000)
    i = int(np.flatnonzero(golden_cross(adjust(daily), cfg)["cross"] == 1)[0])
    store = DataStore(tmp_path)
    store.save("AAA.AX", daily.iloc[: i + 1])
    alerts, _ = scan(store, ["AAA.AX"], cfg, daily.index[i], held={})
    assert alerts[0].filtered_out and any("turnover" in f for f in alerts[0].failed)


def test_summary_text():
    cfg = StrategyConfig(name="t", timeframe="daily", fast=20, slow=50, ma_type="ema")
    assert summary(cfg) == "Sells when the 20-day avg closes below the 50-day avg"


def test_week_level_is_exact_and_used_for_strong_trends():
    from asx_signals.live.levels import cross_level_within
    c = _uptrend(n=200, seed=3, drift=0.004)          # strong trend: a one-day cross is out of reach
    for kind in ("ema", "sma"):
        one = cross_level(c, 20, 50, kind)
        assert one is None or one < c.iloc[-1] * 0.9
        wk = cross_level_within(c, 20, 50, kind, days=5)
        assert wk is not None and wk < c.iloc[-1]
        idx = pd.bdate_range(c.index[-1] + pd.offsets.BDay(), periods=5)
        below = pd.concat([c, pd.Series([wk * 0.999] * 5, index=idx)])
        above = pd.concat([c, pd.Series([wk * 1.001] * 5, index=idx)])
        assert _crossed(below, 20, 50, kind) and not _crossed(above, 20, 50, kind), kind
        # with days=1 it is the same as the next-day level
        nd = cross_level_within(c, 20, 50, kind, days=1)
        assert (one is None and nd is None) or abs(nd - one) < 1e-6 * max(1, one)
    cfg = StrategyConfig(name="t", timeframe="daily", fast=20, slow=50, ma_type="ema")
    p = exit_plan(cfg, pd.DataFrame({"Close": c}), entry_price=float(c.iloc[0]))
    assert p.days == 5 and "5 days running" in p.rule and p.gap is not None and p.gap > 0


def test_atr_matches_hand_calc():
    from asx_signals.signals.indicators import atr
    idx = pd.bdate_range("2026-01-01", periods=4)
    bars = pd.DataFrame({"High": [11, 12, 12, 14], "Low": [9, 10, 9, 11], "Close": [10, 11, 10, 13]},
                        index=idx, dtype=float)
    # true ranges: 2, max(2,2,1)=2, max(3,1,2)=3, max(3,4,1)=4 -> Wilder n=2
    a = atr(bars, 2)
    assert abs(a.iloc[-1] - 3.25) < 1e-9


def test_weekly_buy_shows_risk_line_daily_does_not(tmp_path):
    from asx_signals.live.levels import risk_levels
    daily = make_daily(v_shape(n_down=450, n_up=450))
    store = DataStore(tmp_path)
    for tf, fast, slow in (("weekly", 4, 12), ("daily", 5, 20)):
        cfg = StrategyConfig(name=tf, timeframe=tf, fast=fast, slow=slow)
        from asx_signals.data.bars import make_bars
        sig = golden_cross(make_bars(daily, tf), cfg)
        i = int(np.flatnonzero(sig["cross"] == 1)[0])
        d = sig.index[i]
        store.save("AAA.AX", daily[daily.index <= d])
        alerts, _ = scan(store, ["AAA.AX"], cfg, d, held={}, trade_size=10_000)
        a = alerts[0]
        assert a.action == "BUY" and not a.filtered_out
        if tf == "weekly":
            bars = make_bars(daily, tf, d)
            r = risk_levels(cfg, bars)
            assert r.slow_avg is not None and r.atr_stop is not None and r.atr_stop < a.close
            line = a.line()
            assert "risk: 12w avg" in line and "2xATR" in line
        else:
            assert a.risk_info == "" and "risk:" not in a.line()
