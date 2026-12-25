import numpy as np
import pandas as pd

from asx_signals.backtest.portfolio import simulate_portfolio
from asx_signals.config import Costs
from asx_signals.live.scan import Alert, rank_and_allocate
from asx_signals.ranking import (composite, fundamentals_panel, load_fundamentals, momentum_panel,
                                 settings, snapshot)

IDX = pd.bdate_range("2026-01-01", periods=200)


def test_composite_percentiles_and_missing_ingredients():
    mom = pd.DataFrame({"A": [0.5], "B": [0.1], "C": [-0.2]}, index=IDX[:1])
    fund = pd.DataFrame({"A": [10.0], "B": [90.0], "C": [np.nan]}, index=IDX[:1])
    only_mom = composite({"momentum": mom}, {"momentum": 1})
    assert list(only_mom.iloc[0].sort_values(ascending=False).index) == ["A", "B", "C"]
    both = composite({"momentum": mom, "fundamentals": fund}, {"momentum": 1, "fundamentals": 1})
    assert both.loc[IDX[0], "B"] > both.loc[IDX[0], "A"]          # B's strong fundamentals win the tie-break
    assert np.isclose(both.loc[IDX[0], "C"], only_mom.loc[IDX[0], "C"])  # no fundamentals: momentum only


def test_fundamentals_are_point_in_time(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("# comment\ndate,ticker,score\n2026-02-02,aaa.ax,50\n2026-03-02,AAA.AX,80\n")
    f = load_fundamentals(p)
    panel = fundamentals_panel(f, IDX, ["AAA.AX", "BBB.AX"])
    assert np.isnan(panel.loc["2026-01-30", "AAA.AX"])               # before the first score: nothing
    assert panel.loc["2026-02-27", "AAA.AX"] == 50 and panel.loc["2026-03-02", "AAA.AX"] == 80
    assert panel["BBB.AX"].isna().all()


def test_rank_and_allocate_respects_free_slots():
    def buy(t):
        return Alert(ticker=t, strategy="s", action="BUY", bar_date=IDX[0], close=1, fast_ma=1, slow_ma=1)
    alerts = [buy("LOW"), buy("HIGH"), buy("MID"),
              Alert(ticker="OLD", strategy="s", action="SELL", bar_date=IDX[0], close=1, fast_ma=1, slow_ma=1)]
    scores = pd.DataFrame({"momentum": [0.1, 0.9, 0.5], "fundamentals": [np.nan] * 3, "score": [0.2, 0.9, 0.6]},
                          index=["LOW", "HIGH", "MID"])
    out = rank_and_allocate(alerts, scores, open_positions=24, max_positions=25)   # 1 free + 1 from the SELL
    buys = [a for a in out if a.action == "BUY"]
    assert [a.ticker for a in buys] == ["HIGH", "MID", "LOW"] and [a.rank for a in buys] == [1, 2, 3]
    assert [a.skipped for a in buys] == [False, False, True]
    assert "[paper full - signal still valid]" in buys[2].line() and "#1 BUY" in buys[0].line()


def test_portfolio_uses_rank_panel_and_snapshot_matches():
    closes = pd.DataFrame({"A": np.linspace(10, 20, 200), "B": np.linspace(10, 12, 200)}, index=IDX)
    opens = closes.shift(1).fillna(closes.iloc[0])
    entries = pd.DataFrame(False, index=IDX, columns=closes.columns)
    entries.iloc[150] = True
    exits = pd.DataFrame(False, index=IDX, columns=closes.columns)
    panels = {"Open": opens, "Close": closes, "long_entry": entries, "long_exit": exits}
    nc = Costs(commission_pct=0, commission_min=0, slippage_pct=0)
    by_mom = simulate_portfolio(panels, nc, 1000, 1, momentum_bars=126)
    assert by_mom.trades.iloc[0]["ticker"] == "A"
    prefer_b = pd.DataFrame({"A": 0.1, "B": 0.9}, index=IDX)
    by_rank = simulate_portfolio(panels, nc, 1000, 1, rank_panel=prefer_b)
    assert by_rank.trades.iloc[0]["ticker"] == "B"
    snap = snapshot({c: closes[c] for c in closes}, "daily", settings(None), IDX[-1])
    assert snap.loc["A", "score"] > snap.loc["B", "score"] and np.isnan(snap.loc["A", "fundamentals"])


def test_default_ranking_settings_and_validation():
    s = settings(None)
    assert s["weights"] == {"momentum": 1.0, "fundamentals": 0.0}
    assert settings({"weights": {"fundamentals": 0.5}})["weights"] == {"momentum": 1.0, "fundamentals": 0.5}
    import pytest
    with pytest.raises(ValueError):
        settings({"weights": {"vibes": 1}})
    assert momentum_panel(pd.DataFrame({"A": [1.0, 2.0]}), 1).iloc[1, 0] == 1.0
