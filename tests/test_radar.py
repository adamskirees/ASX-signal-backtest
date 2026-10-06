import numpy as np
import pandas as pd

from asx_signals.config import StrategyConfig
from asx_signals.data.bars import adjust
from asx_signals.data.store import DataStore
from asx_signals.live.radar import format_radar, market_state, radar, trigger_price
from asx_signals.live.sheets import RADAR, radar_tab
from asx_signals.signals.reversal import oversold_reversal
from conftest import make_daily

CFG = StrategyConfig(name="rev", timeframe="daily", fast=20, slow=200, ma_type="sma", min_turnover=0,
                     kind="oversold_reversal",
                     reversal={"min_discount": 0.25, "lookback": 60, "trigger": "reclaim", "quality_bars": 250,
                               "target_pct": None},
                     exits={"stop_loss_pct": 0.15, "trailing_stop_pct": 0.2},
                     filters={"market_trend": {"ma_weeks": 40, "below": True}})


def _crash(n_up=700, n_down=40, top=100.0, drop=0.40, n_flat=10):
    """Long uptrend, then a fast 40% fall, then drifting lower (still below its 20-day avg)."""
    up = np.linspace(50, top, n_up)
    down = np.linspace(top, top * (1 - drop), n_down)
    flat = np.linspace(top * (1 - drop), top * (1 - drop) * 0.98, n_flat)
    return np.concatenate([up, down, flat])


def test_set_up_stock_is_on_the_radar_with_exact_trigger(tmp_path):
    daily = make_daily(_crash())
    store = DataStore(tmp_path)
    store.save("CSL.AX", daily)
    as_of = daily.index[-1]
    rows = radar(store, ["CSL.AX"], CFG, as_of)
    assert len(rows) == 1
    r = rows[0]
    assert r.vs_slow < -0.25 and r.off_high < -0.35 and not r.above_fast and 0 < r.days_left <= 60
    assert abs(r.trigger - daily["Close"].iloc[-19:].mean()) < 1e-9 and r.gap > 0

    # a close just above the trigger tomorrow is the strategy's BUY; just below is not
    nxt = daily.index[-1] + pd.offsets.BDay()
    for px, expect in ((r.trigger * 1.001, True), (r.trigger * 0.999, False)):
        extra = daily.iloc[[-1]].copy()
        extra.index = [nxt]
        extra[["Open", "High", "Low", "Close", "AdjClose"]] = px
        sig = oversold_reversal(adjust(pd.concat([daily, extra])), CFG)
        assert bool(sig["long_entry"].iloc[-1]) is expect


def test_held_and_unset_stocks_are_left_off(tmp_path):
    store = DataStore(tmp_path)
    store.save("CSL.AX", make_daily(_crash()))
    store.save("UP.AX", make_daily(np.linspace(10, 20, 800)))
    as_of = store.load("CSL.AX").index[-1]
    assert [r.ticker for r in radar(store, ["CSL.AX", "UP.AX"], CFG, as_of)] == ["CSL.AX"]
    assert radar(store, ["CSL.AX", "UP.AX"], CFG, as_of, held={"CSL.AX"}) == []


def test_market_state_and_message(tmp_path):
    bench = make_daily(np.concatenate([np.linspace(100, 120, 400), np.linspace(120, 100, 60)]))
    m = market_state(CFG, bench, bench.index[-1])
    assert m.ok is True and m.pct < 0
    store = DataStore(tmp_path)
    store.save("CSL.AX", make_daily(_crash()))
    rows = radar(store, ["CSL.AX"], CFG, store.load("CSL.AX").index[-1])
    title, body = format_radar(CFG, rows, m, bench.index[-1])
    assert "1 stock(s) set up" in title and "BUYs LIVE" in body and "CSL.AX" in body
    tab = radar_tab(rows, [title, "Market ..."])
    assert tab.name == RADAR and tab.rows[tab.header_row][0] == "Ticker" and tab.rows[tab.header_row + 1][0] == "CSL.AX"


def test_trigger_price_ema_and_sma():
    c = pd.Series(np.linspace(10, 8, 60))
    assert abs(trigger_price(c, 20, "sma") - c.iloc[-19:].mean()) < 1e-12
    assert trigger_price(c, 20, "ema") is not None


def test_market_state_uses_completed_weeks_like_the_buy_filter():
    import numpy as np
    import pandas as pd
    from asx_signals.config import StrategyConfig
    from asx_signals.data.bars import adjust
    from asx_signals.live.radar import market_state
    from asx_signals.signals.filters import market_trend
    from conftest import make_daily
    idx = pd.bdate_range("2024-01-01", "2026-10-06")
    px = np.full(len(idx), 100.0)
    px[-7:-2] = 90.0                       # last full week (to Fri 2 Oct) well below average ...
    px[-2:] = 130.0                        # ... then Mon/Tue jump above it
    bench = make_daily(px, start="2024-01-01")
    cfg = StrategyConfig(name="r", timeframe="daily", fast=20, slow=200, kind="oversold_reversal",
                         filters={"market_trend": {"ma_weeks": 40, "below": True}})
    as_of = bench.index[-1]
    m = market_state(cfg, bench, as_of)
    f = market_trend(adjust(bench), bench.index, ma_weeks=40, below=True)
    assert m.ok is True and bool(f.iloc[-1]) is True and m.pct < 0
