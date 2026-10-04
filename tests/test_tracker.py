import numpy as np
import pandas as pd

from asx_signals.config import StrategyConfig
from asx_signals.data.store import DataStore
from asx_signals.live.scan import scan
from asx_signals.live.tracker import append, load_log, open_positions, track_record
from conftest import make_daily, v_shape


def row(date, ticker, action, price, strategy="s", reason="signal"):
    return {"logged_at": "2026-01-01 08:30", "bar_date": date, "strategy": strategy, "ticker": ticker,
            "action": action, "price": price, "reason": reason}


def test_log_positions_and_dedupe(tmp_path):
    p = tmp_path / "live" / "log.csv"
    assert append(p, [row("2026-01-05", "AAA.AX", "BUY", 10), row("2026-01-05", "BBB.AX", "BUY", 20)]) == 2
    assert append(p, [row("2026-01-05", "AAA.AX", "BUY", 10)]) == 0            # same signal twice: ignored
    append(p, [row("2026-01-09", "AAA.AX", "SELL", 12), row("2026-01-09", "CCC.AX", "BUY_FILTERED", 5, reason="weekly_trend")])
    log = load_log(p)
    held = open_positions(log, "s")
    assert set(held) == {"BBB.AX"} and held["BBB.AX"]["entry_price"] == 20
    assert open_positions(log, "other") == {}


def test_track_record_returns_vs_index(tmp_path):
    p = tmp_path / "log.csv"
    append(p, [row("2026-01-05", "AAA.AX", "BUY", 10), row("2026-02-02", "AAA.AX", "SELL", 12),
               row("2026-01-12", "BBB.AX", "BUY", 20)])
    bench = pd.Series([100.0, 105.0, 110.0], index=pd.to_datetime(["2026-01-05", "2026-02-02", "2026-03-02"]))
    tr = track_record(load_log(p), {"AAA.AX": 11.0, "BBB.AX": 25.0}, bench).set_index("ticker")
    assert np.isclose(tr.loc["AAA.AX", "return"], 0.2) and tr.loc["AAA.AX", "status"] == "closed"
    assert np.isclose(tr.loc["AAA.AX", "index_return"], 0.05)
    assert np.isclose(tr.loc["BBB.AX", "return"], 0.25) and tr.loc["BBB.AX", "status"] == "open"


def test_scan_with_positions_buys_new_and_sells_only_held(tmp_path):
    cfg = StrategyConfig(name="t", timeframe="daily", fast=5, slow=20)
    store = DataStore(tmp_path)
    daily = make_daily(v_shape())
    from asx_signals.data.bars import adjust
    from asx_signals.signals.golden_cross import golden_cross
    i = int(np.flatnonzero(golden_cross(adjust(daily), cfg)["cross"] == 1)[0])
    store.save("AAA.AX", daily.iloc[: i + 1])
    alerts, _ = scan(store, ["AAA.AX"], cfg, daily.index[i], held={})
    assert [a.action for a in alerts] == ["BUY"]
    alerts, _ = scan(store, ["AAA.AX"], cfg, daily.index[i], held={"AAA.AX": {"entry_date": daily.index[i - 50],
                                                                              "entry_price": 1.0}})
    assert alerts == []                                   # already held: no second BUY

    # rise then fall: a death cross only produces a SELL if we hold the stock
    prices = np.concatenate([np.linspace(10, 20, 200), np.linspace(20, 8, 200)])
    d2 = make_daily(prices)
    j = int(np.flatnonzero(golden_cross(adjust(d2), cfg)["cross"] == -1)[0])
    store.save("BBB.AX", d2.iloc[: j + 1])
    assert scan(store, ["BBB.AX"], cfg, d2.index[j], held={})[0] == []
    held = {"BBB.AX": {"entry_date": d2.index[100], "entry_price": 15.0}}
    sells = scan(store, ["BBB.AX"], cfg, d2.index[j], held=held)[0]
    assert [a.action for a in sells] == ["SELL"] and sells[0].reason == "signal"


def test_scan_applies_stop_loss_to_held_position(tmp_path):
    cfg = StrategyConfig(name="t", timeframe="daily", fast=5, slow=20, exits={"stop_loss_pct": 0.1})
    store = DataStore(tmp_path)
    d = make_daily(np.concatenate([np.linspace(10, 20, 100), np.full(5, 20.0), [17.5]]))
    store.save("AAA.AX", d)
    held = {"AAA.AX": {"entry_date": d.index[100], "entry_price": 20.0}}
    alerts, _ = scan(store, ["AAA.AX"], cfg, d.index[-1], held=held)
    assert [(a.action, a.reason) for a in alerts] == [("SELL", "stop loss")]


def test_seed_rows_respects_held_and_slots():
    import pandas as pd
    from asx_signals.live.tracker import COLUMNS, open_positions, seed_rows, track_record

    log = pd.DataFrame([("2026-10-01 08:00", "2026-09-30", "trend", "AAA.AX", "BUY", 10.0, "signal")], columns=COLUMNS)
    log["bar_date"] = pd.to_datetime(log["bar_date"])
    pt = pd.DataFrame({"ticker": ["AAA.AX", "BBB.AX", "CCC.AX", "DDD.AX"],
                       "entry_date": ["2026-09-01", "2026-08-01", "2026-09-21", "2026-09-28"],
                       "entry_price": [9.0, 5.0, 18.83, 6.58], "open": [True, True, True, False]})
    tr = pd.DataFrame({"ticker": ["CCC.AX"], "entry_date": ["2026-09-21"], "signal_date": ["2026-09-18"]})
    rows, notes = seed_rows(log, "trend", pt, tr, max_positions=2, logged_at="now")
    assert [r["ticker"] for r in rows] == ["BBB.AX"]          # AAA already held; one free slot; DDD closed
    assert any("CCC.AX not seeded" in n for n in notes)
    rows, _ = seed_rows(log, "trend", pt, tr, max_positions=25, logged_at="now")
    ccc = next(r for r in rows if r["ticker"] == "CCC.AX")
    assert ccc["bar_date"] == pd.Timestamp("2026-09-18") and ccc["reason"].startswith("seeded")
    new = pd.concat([log, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
    assert set(open_positions(new, "trend")) == {"AAA.AX", "BBB.AX", "CCC.AX"}
    rec = track_record(new, {"AAA.AX": 11, "BBB.AX": 6, "CCC.AX": 20}, None)
    assert dict(zip(rec["ticker"], rec["origin"])) == {"AAA.AX": "live", "BBB.AX": "seeded", "CCC.AX": "seeded"}
