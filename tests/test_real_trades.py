import numpy as np
import pandas as pd

from asx_signals.config import load_settings
from asx_signals.data.store import DataStore
from asx_signals.live import real_trades as rt
from conftest import make_daily

HDR = ["DATE", "STOCK", "STRATEGY", "BUY PRICE", "ACCOUNT", "STATUS", "SELL PRICE", "SHARES", "SELL DATE",
       "COMMENT AT OPEN"]


def _store(tmp_path):
    n = 700
    up_down = np.concatenate([np.linspace(10, 20, n - 60), np.linspace(20, 16, 60)])     # trend ended
    steady = np.linspace(10, 20, n)                                                        # trend intact
    store = DataStore(tmp_path)
    store.save("AAA.AX", make_daily(up_down, start="2024-01-01"))
    store.save("BBB.AX", make_daily(steady, start="2024-01-01"))
    store.save("CCC.AX", make_daily(np.full(n, 5.0), start="2024-01-01"))
    settings = load_settings()
    store.save(settings.benchmark, make_daily(np.full(n, 100.0), start="2024-01-01"))
    return store, settings, make_daily(steady, start="2024-01-01").index


def test_parse_rows():
    values = [["junk"], HDR,
              ["06/10/2026", "QBE", "Daily Fast", "$23.61", "Portfolio", "OPEN", "", "", "", "solid"],
              ["04/09/2026", "Challenger", "trend", "$9.88", "Strawman", "OPEN"],
              ["02/10/2026", "CAR", "wEEKLY Long", "22.50", "Super", "OPEN"],
              ["05/10/2026", "ASB", "Reversal", "4.33", "Axel", "CLOSED", "", "", ""],
              ["", "Mystery Co", "own", "", "", ""]]
    t = rt.parse_rows(values, {"QBE.AX", "CGF.AX", "CAR.AX", "ASB.AX"})
    assert [x.ticker for x in t] == ["QBE.AX", "CGF.AX", "CAR.AX", "ASB.AX", None]
    assert [x.strategy for x in t][:4] == ["daily_fast_wk_state", "daily_fast_wk_state", "weekly_long_state",
                                           "reversal_daily_selloff"]
    assert t[0].buy == 23.61 and t[0].date == pd.Timestamp("2026-10-06") and t[0].comment == "solid"
    assert t[3].problems == ["closed but no sell price"]
    assert "not recognised" in t[4].problems[0] and "buy price missing" in t[4].problems


def test_evaluate_flags_exits_and_tracks(tmp_path):
    store, settings, idx = _store(tmp_path)
    as_of = idx[-1]
    buy_day = idx[-30]
    d = buy_day.strftime("%d/%m/%Y")
    values = [HDR,
              [d, "AAA", "trend", "19.5", "Super", "OPEN", "", "100"],
              [d, "BBB", "trend", "18.0", "Portfolio", "OPEN"],
              [d, "CCC", "own pick", "4.0", "Portfolio", "OPEN"],
              [d, "BBB", "trend", "18.0", "Old", "CLOSED", "19.0", "10", as_of.strftime("%d/%m/%Y")]]
    df = rt.evaluate(rt.parse_rows(values, set(store.tickers())), store, settings, as_of).set_index("account")
    assert df.loc["Super", "sell_today"] != ""                         # 20 EMA below 50 EMA: strategy is out
    assert abs(df.loc["Super", "pnl"] - (df.loc["Super", "last"] - 19.5) * 100) < 1e-6
    assert df.loc["Portfolio", "sell_today"].tolist() == ["", ""]
    bbb = df[(df["stock"] == "BBB") & (df["status"] == "open")].iloc[0]
    assert bbb["sell_below"] < bbb["last"] and bbb["distance"] < 0
    ccc = df[df["stock"] == "CCC"].iloc[0]
    assert ccc["strategy"] == "own pick" and pd.isna(ccc["sell_below"]) and abs(ccc["ret"] - 0.25) < 1e-9
    assert abs(df.loc["Old", "ret"] - (19 / 18 - 1)) < 1e-9 and df.loc["Old", "status"] == "closed"
    title, body = rt.format_message(df.reset_index(), as_of)
    assert title.startswith("Your trades: 1 SELL, 3 open") and body.startswith("SELL AAA")
    assert "own pick - no exit rule" in body
    tab = rt.tracking_tab(df.reset_index(), "now")
    assert tab.name == rt.OUT_TAB and tab.rows[tab.header_row][0] == "Stock"


def test_reversal_stop_loss_from_your_buy_price(tmp_path):
    store, settings, idx = _store(tmp_path)
    # bought CCC (flat at 5.00) at 6.00: 16.7% down -> below the 15% stop loss
    values = [HDR, [idx[-20].strftime("%d/%m/%Y"), "CCC", "Reversal", "6.00", "Super", "OPEN"]]
    df = rt.evaluate(rt.parse_rows(values, set(store.tickers())), store, settings, idx[-1])
    assert df["sell_today"].iloc[0] == "stop loss"
