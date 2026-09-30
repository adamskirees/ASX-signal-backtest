import numpy as np
import pandas as pd

from asx_signals.config import StrategyConfig, load_settings, load_watchlist
from asx_signals.data.store import DataStore
from asx_signals.live.scan import format_report, scan
from conftest import make_daily, v_shape


class FakeYahoo:
    """Stands in for Yahoo: serves slices of a fixed history and records calls."""

    def __init__(self, frames):
        self.frames, self.calls = frames, []

    def __call__(self, tickers, start=None, period=None):
        self.calls.append((tuple(tickers), start))
        return {t: self.frames[t].loc[start:] for t in tickers if t in self.frames}


def test_store_incremental_update(tmp_path):
    full = make_daily(np.linspace(10, 20, 300))
    store = DataStore(tmp_path)
    store.update(["AAA.AX", "ZZZ.AX"], downloader=FakeYahoo({"AAA.AX": full.iloc[:250]}), retry_pause=0)
    assert len(store.load("AAA.AX")) == 250 and store.load("ZZZ.AX") is None

    yahoo = FakeYahoo({"AAA.AX": full})
    status = store.update(["AAA.AX"], downloader=yahoo)
    assert len(store.load("AAA.AX")) == 300 and status["AAA.AX"] == "+50 rows"
    assert yahoo.calls[0][1] != "2000-01-01"  # only the recent tail was requested


def test_store_retries_false_delisted(tmp_path):
    full = make_daily(np.linspace(10, 20, 100))

    class Flaky(FakeYahoo):
        def __call__(self, tickers, start=None, period=None):
            self.calls.append((tuple(tickers), start))
            if len(self.calls) == 1:  # first (big-batch) call wrongly returns nothing
                return {}
            return {t: self.frames[t] for t in tickers if t in self.frames}

    status = DataStore(tmp_path).update(["AAA.AX", "BAD.AX"], downloader=Flaky({"AAA.AX": full}), retry_pause=0)
    assert status["AAA.AX"].endswith("(retry)") and status["BAD.AX"] == "no data"


def test_store_refetches_when_dividend_rebases_history(tmp_path):
    old = make_daily(np.linspace(10, 20, 250))
    new = make_daily(np.linspace(10, 20, 300), div_factor=0.95)  # a dividend re-based AdjClose
    store = DataStore(tmp_path)
    store.update(["AAA.AX"], downloader=FakeYahoo({"AAA.AX": old}))
    status = store.update(["AAA.AX"], downloader=FakeYahoo({"AAA.AX": new}))
    assert status["AAA.AX"].startswith("re-downloaded")
    assert np.allclose(store.load("AAA.AX")["AdjClose"] / store.load("AAA.AX")["Close"], 0.95)


def test_scan_reports_cross_on_latest_bar_only(tmp_path):
    prices = v_shape()
    daily = make_daily(prices)
    store = DataStore(tmp_path)
    cfg = StrategyConfig(name="t", timeframe="daily", fast=5, slow=20)
    from asx_signals.data.bars import adjust
    from asx_signals.signals.golden_cross import golden_cross
    i = int(np.flatnonzero(golden_cross(adjust(daily), cfg)["cross"] == 1)[0])

    store.save("AAA.AX", daily.iloc[: i + 1])  # data ends on the cross bar
    as_of = daily.index[i]
    alerts, bar_date = scan(store, ["AAA.AX"], cfg, as_of)
    assert [a.action for a in alerts] == ["BUY"] and bar_date == daily.index[i]

    store.save("AAA.AX", daily.iloc[: i + 3])  # two bars later: no new alert
    alerts, _ = scan(store, ["AAA.AX"], cfg, daily.index[i + 2])
    assert alerts == []
    title, body = format_report(cfg, alerts, daily.index[i + 2], 1)
    assert "No new signals" in body


def test_repo_config_loads():
    settings = load_settings()
    assert {"weekly_long", "daily_fast"} <= set(settings.strategies)
    tickers = load_watchlist()
    assert len(tickers) == len(set(tickers)) and all(t.endswith(".AX") for t in tickers)


def test_ticker_changes_consistent_with_watchlist():
    import yaml
    from asx_signals.config import CONFIG_DIR

    changes = yaml.safe_load((CONFIG_DIR / "ticker_changes.yaml").read_text())
    watch = set(load_watchlist())
    removed = (set(changes["renamed"]) | set(changes["merged_into_listed_company"])
               | set(changes["acquired_or_delisted"]) | set(changes["no_yahoo_data"]["tickers"]))
    assert not removed & watch, f"removed codes back in watchlist: {sorted(removed & watch)}"
    successors = {v["now"] for sec in ("renamed", "merged_into_listed_company") for v in changes[sec].values()}
    assert successors <= watch, f"successor codes missing from watchlist: {sorted(successors - watch)}"
