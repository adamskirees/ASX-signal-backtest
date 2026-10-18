import numpy as np
import pandas as pd

from asx_signals.data.store import DataStore
from asx_signals.live import holdings as hw
from asx_signals.live import real_trades as rt
from conftest import make_daily

TRADES_HDR = ["DATE", "STOCK", "STRATEGY", "BUY PRICE", "ACCOUNT", "STATUS"]


def _shock_path(day2):
    """Steady uptrend for 300 days, then a 15% drop on 8x volume, then day 2 (`day2` change)."""
    up = np.linspace(10, 20, 300)
    px = np.concatenate([up, [up[-1] * 0.85], [up[-1] * 0.85 * (1 + day2)]])
    d = make_daily(px, start="2025-01-01")
    d.iloc[-2, d.columns.get_loc("Volume")] = 8_000_000
    return d


def _trend_break():
    """Up, then a slide: the 20 EMA crosses below the 50 EMA on some day (no shocks)."""
    px = np.concatenate([np.linspace(10, 20, 250), np.linspace(20, 15, 80)])
    return make_daily(px, start="2025-01-01")


def test_parse_holdings_and_combine():
    values = [["My stuff"], ["Stock", "Account", "Shares", "Buy price", "Notes"],
              ["PXA", "Super", "1,000", "$15.20", "regulator risk"],
              ["wisetech", "Portfolio", "50"],
              ["Mystery Co"],
              ["PXA", "SMSF", "200"]]
    h = hw.parse_holdings(values)
    assert [x.ticker for x in h[:2]] == ["PXA.AX", "WTC.AX"]
    assert h[0].shares == 1000 and h[0].buy == 15.2 and h[0].notes == "regulator risk"
    assert "not recognised" in h[2].problems[0]
    trades = rt.parse_rows([TRADES_HDR, ["06/10/2026", "QBE", "trend", "23.6", "Portfolio", "OPEN"],
                            ["06/10/2026", "WTC", "trend", "40", "Axel", "OPEN"],
                            ["01/09/2026", "CCC", "own pick", "4", "Super", "OPEN"],
                            ["01/09/2026", "DDD", "trend", "4", "Super", "CLOSED"]], set())
    w = {x.ticker: x for x in hw.combine(h, trades)}
    assert set(w) == {"PXA.AX", "WTC.AX", "Mystery Co", "QBE.AX", "CCC.AX"}      # closed DDD dropped
    assert w["PXA.AX"].accounts == ["Super", "SMSF"] and w["PXA.AX"].shares == 1200
    assert w["WTC.AX"].sources == ["holdings", "trades"] and w["WTC.AX"].own_pick   # in MY HOLDINGS -> own
    assert not w["QBE.AX"].own_pick and w["CCC.AX"].own_pick


def test_shock_then_day2(tmp_path):
    d = _shock_path(-0.05)
    s = hw.check(d, d.index[-2])
    assert s["alert"] == "SHOCK" and s["uptrend"] and "15.0%" in s["detail"] and "8.0x" in s["detail"]
    s2 = hw.check(d, d.index[-1])
    assert s2["alert"] == "DAY 2" and "no dividend" in s2["detail"] and "-20%" in s2["detail"]
    held = _shock_path(+0.03)
    s3 = hw.check(held, held.index[-1])
    assert s3["alert"] == "" and "held up on day 2" in s3["detail"]
    quiet = make_daily(np.linspace(10, 20, 300), start="2025-01-01")
    assert hw.check(quiet, quiet.index[-1])["alert"] == ""


def test_big_drop_on_normal_volume_is_not_a_shock():
    d = _shock_path(-0.05)
    d.iloc[-2, d.columns.get_loc("Volume")] = 1_500_000      # only 1.5x normal
    assert hw.check(d, d.index[-2])["alert"] == ""


def test_trend_break_only_for_own_holdings(tmp_path):
    d = _trend_break()
    store = DataStore(tmp_path)
    store.save("CCC.AX", d)
    from asx_signals.signals.indicators import moving_average
    e20, e50 = moving_average(d["Close"], 20, "ema"), moving_average(d["Close"], 50, "ema")
    cross = d.index[(e20 < e50) & (e20.shift(1) >= e50.shift(1))][0]
    own = hw.Holding(ticker="CCC.AX", stock="CCC", sources=["holdings"])
    strat = hw.Holding(ticker="CCC.AX", stock="CCC", sources=["trades"], own_pick=False)
    df = hw.evaluate([own, strat], store, cross)
    assert df["alert"].tolist() == ["TREND", ""]
    title, body = hw.format_message(df, cross)
    assert "1 alert" in title and "TREND: CCC" in body


def test_evaluate_message_and_missing(tmp_path):
    store = DataStore(tmp_path)
    store.save("PXA.AX", _shock_path(-0.07))
    h = hw.parse_holdings([["STOCK", "ACCOUNT", "BUY PRICE"], ["PXA", "Super", "20"], ["ZZZ", "Super"]])
    df = hw.evaluate(h, store, pd.Timestamp("2030-01-01"))
    pxa = df.set_index("stock").loc["PXA"]
    assert pxa["alert"] == "DAY 2" and pxa["ret"] < -0.15
    assert df.set_index("stock").loc["ZZZ", "problems"] == "no price data - check the code"
    title, body = hw.format_message(df, pd.Timestamp("2026-04-02"))
    assert title.startswith("Holdings watch: 1 alert, 2 stocks") and "DAY 2: PXA (Super)" in body
    assert "ZZZ: no price data" in body
    tab = hw.watch_tab(df, "now")
    assert tab.name == hw.OUT_TAB and tab.rows[tab.header_row][0] == "Stock"
